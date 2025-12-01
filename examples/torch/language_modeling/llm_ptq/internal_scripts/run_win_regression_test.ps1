param(
    [string]$BranchName = "nightly"
)

# Set default encoding for Out-File
$PSDefaultParameterValues['Out-File:Encoding'] = 'utf8'
Write-Output $PSDefaultParameterValues['Out-File:Encoding']

# Set download API and prefix based on branch
switch ($BranchName) {
    "nightly" {
        $QK_NIGHTLY_API = 'https://xcoartifactory.xilinx.com/artifactory/api/storage/uai-pip-local/amd-quark-nightly?lastModified'
        $QK_DOWN_PREFIX = 'https://xcoartifactory/artifactory/uai-pip-local/amd-quark-nightly'
    }
    "0.8" {
        $QK_NIGHTLY_API = 'https://xcoartifactory.xilinx.com/artifactory/api/storage/uai-pip-local/com/amd/quark/release/0.8?lastModified'
        $QK_DOWN_PREFIX = 'https://xcoartifactory/artifactory/uai-pip-local/com/amd/quark/release/0.8'
    }
    "0.10" {
        $QK_NIGHTLY_API = 'https://xcoartifactory.xilinx.com/artifactory/api/storage/uai-pip-local/com/amd/quark/release/0.10?lastModified'
        $QK_DOWN_PREFIX = 'https://xcoartifactory/artifactory/uai-pip-local/com/amd/quark/release/0.10'
    }
    default {
        Write-Error "Unknown branch $BranchName"
        exit 1
    }
}

# Script root directory and conda environment name
$PROJ_ROOT = Split-Path -Parent $MyInvocation.MyCommand.Definition
$QUARK_CENAME = "$(Get-Date -Format "yyyyMMdd")_gpu"

Write-Output "Entry script homedir: $PROJ_ROOT"
cd $PROJ_ROOT

$LATEST_OUTPUT = "${PROJ_ROOT}/$(Get-Date -Format "MMdd_HHmmss").json"

# Use TLS1.2 for secure connection
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

# Get latest upload information
$response = Invoke-WebRequest -Uri $QK_NIGHTLY_API

if ($response.StatusCode -eq 200) {
    Write-Output "URL is accessible."
} else {
    Write-Output "URL is not accessible. Status code: $($response.StatusCode)"
    exit 1
}

# Download JSON with latest file info
Invoke-WebRequest -Uri $QK_NIGHTLY_API -OutFile $LATEST_OUTPUT
$jp = Get-Content $LATEST_OUTPUT -Raw | ConvertFrom-Json
$fn_url = $jp.uri
Write-Output "url -> $fn_url"

# Determine file type (zip or whl)
if ($fn_url -match 'amd_quark.+\.zip') {
    $qk_dir = [regex]::Match($fn_url, "(amd_quark.+)(?=\.zip)").Value
} elseif ($fn_url -match 'amd_quark.+-py3.+\.whl') {
    $qk_dir = [regex]::Match($fn_url, "(amd_quark.+)(?=-py3)").Value
} else {
    Write-Output "Not found whl or zip from $LATEST_OUTPUT, exited"
    exit 2
}
Write-Output "qk_dir -> $qk_dir"

# Download and extract files
if (Test-Path -Path ./$qk_dir/) { Remove-Item -Recurse ./$qk_dir/ }
if (Test-Path -Path ./$qk_dir.zip) { Remove-Item ./$qk_dir.zip }

Write-Output "Downloading $QK_DOWN_PREFIX/$qk_dir.zip"
Invoke-WebRequest -Uri "$QK_DOWN_PREFIX/$qk_dir.zip" -OutFile "$PROJ_ROOT/$qk_dir.zip"
Expand-Archive -Path "./$qk_dir.zip" -DestinationPath "./"

if ($?) {
    Write-Host "Uncompress successful, removing zip and json file."
    Remove-Item "./$qk_dir.zip"
    Remove-Item $LATEST_OUTPUT
} else {
    Write-Host "Uncompress failed"
    exit 2
}

# GPU patch files copy
$sourceFolder = Join-Path -Path $PROJ_ROOT -ChildPath 'needed_files'
$destinationFolder = "$env:USERPROFILE\AppData\Local\torch_extensions\torch_extensions\Cache\py310_cu121\kernel_ext"

if (-Not (Test-Path -Path $sourceFolder)) { Write-Output "Source folder missing: $sourceFolder"; exit 2 }
if (-Not (Test-Path -Path $destinationFolder)) { Write-Output "Destination folder missing: $destinationFolder"; exit 2 }

Copy-Item -Path "$sourceFolder\*" -Destination $destinationFolder -Recurse -Force
Write-Output "Files have been successfully copied to the destination folder."

# Prepare run directories
$PROJ_DIR = "$PROJ_ROOT/$qk_dir"
$PROJ_TWEAK = $PROJ_ROOT
$RUN_DIR = "$PROJ_DIR/examples/torch/language_modeling/llm_ptq"

New-Item -Path "$RUN_DIR" -Name "internal_scripts" -ItemType "Directory" -Force
Copy-Item "$PROJ_TWEAK/win_gpucase.ps1" "$RUN_DIR/internal_scripts/"
Copy-Item "$PROJ_TWEAK/win_gpu_whl.yml" "$PROJ_DIR/"

cd $PROJ_DIR
Add-Content -Value "`r`n    - $(ls ./*whl | Split-Path -Leaf)" -Path "$PROJ_DIR/win_gpu_whl.yml"

# Activate conda base
Invoke-Expression "& 'C:\Users\siywang\AppData\Local\miniforge3\shell\condabin\conda-hook.ps1' ; conda activate 'C:\Users\siywang\AppData\Local\miniforge3' "

# Check existing environment
$has_conda_env = conda info -e | Select-String -Pattern $QUARK_CENAME -Quiet
if ($has_conda_env -eq $null) {
    Write-Host "Creating new conda env $QUARK_CENAME"
} else {
    Write-Host "Remove existing conda env $QUARK_CENAME, recreate"
    conda env remove -y -q -n $QUARK_CENAME
}

# Create environment from YAML
conda env create --file "$PROJ_DIR/win_gpu_whl.yml" -y -q -n $QUARK_CENAME
conda info -e

conda activate $QUARK_CENAME
if ($?) { Write-Host "conda activate successful" } else { Write-Host "conda activate failed"; exit 2 }

# Install requirements
cd $RUN_DIR
pip install -r requirements.txt
pip install -r ../../../contrib/llm_eval/requirements.txt

# Run regression script
& ./internal_scripts/run_regression_win.ps1
