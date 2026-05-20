#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# install_quark.ps1 - Quark installation and conda environment management script
#
# This script provides functions for managing conda environments, installing Quark,
# and verifying kernel compilation on Windows. It is designed to be called from
# other PowerShell scripts (e.g., test_kernel_build.ps1) with a function name as
# the first argument.
#
# Usage:
#   .\install_quark.ps1 <function_name> [arguments...]
#
# Functions:
#   - set_conda: Create and activate conda environment, install dependencies
#   - unset_conda: Deactivate and remove conda environment
#   - install_requirements: Install Python requirements and transformers
#   - verify_quark_basic_import: Verify basic Quark import works
#   - verify_quark_import_with_kernel_build: Verify Quark imports with kernel compilation
#   - detect_pytorch_extension_subdir: Detect PyTorch extension subdirectory
#   - check_kernel_binaries: Verify kernel binaries exist after compilation
#   - clean_quark_torch_extensions_cache: Clean PyTorch extensions cache
#   - install_quark_from_current_src: Install Quark from source (editable or wheel)

param(
    [Parameter(Mandatory=$true, Position=0)]
    [string]$FunctionName,

    [Parameter(ValueFromRemainingArguments=$true)]
    [string[]]$Arguments
)

${ErrorActionPreference} = "Stop"

# Visual Studio configuration - update these variables to change Visual Studio version
# Note: Visual Studio 2022 version is "2022"
# Note: Visual Studio 2026 version is "18"
${VS_VERSION} = "2022"
${VS_EDITION} = "Community"
${VS_VCVARS_PATH} = "C:\Program Files\Microsoft Visual Studio\${VS_VERSION}\${VS_EDITION}\VC\Auxiliary\Build\vcvarsx86_amd64.bat"

${HERE} = Split-Path -Parent ${MyInvocation}.MyCommand.Path

<#
.SYNOPSIS
    Executes a command with Visual Studio build environment configured.

.DESCRIPTION
    Sets up Visual Studio environment by calling vcvars.bat and then executes
    the provided command. Uses cmd /c because vcvars is a batch file that
    modifies environment variables, which PowerShell cannot directly source.

.PARAMETER Command
    The command to execute with Visual Studio environment configured.
#>
function Invoke-WithVisualStudio {
    param(
        [string]$Command
    )
    if (-not (Test-Path ${VS_VCVARS_PATH})) {
        Write-Error "Visual Studio vcvars batch file not found at ${VS_VCVARS_PATH}"
        exit 1
    }

    # Execute command with Visual Studio environment
    & cmd /c "`"${VS_VCVARS_PATH}`" && ${Command}"
    if (${LASTEXITCODE} -ne 0) {
        Write-Error "Command failed: ${Command}"
        exit 1
    }
}

<#
.SYNOPSIS
    Creates and activates a conda environment with all required dependencies.

.DESCRIPTION
    Creates a new conda environment, activates it by manually updating PATH and
    setting CONDA_PREFIX/CONDA_DEFAULT_ENV, installs PyTorch, ONNX Runtime,
    and other dependencies. This function ensures the conda environment persists
    across PowerShell script calls by setting environment variables that child
    scripts can use.

.PARAMETER CondaDir
    Path to conda installation directory (e.g., C:\Users\user\miniforge3).

.PARAMETER PythonVersion
    Python version to install (e.g., "3.13").

.PARAMETER CondaEnvName
    Name for the conda environment to create.

.PARAMETER OnnxRuntimeVersion
    ONNX Runtime version to install (can be empty to skip installation).

.PARAMETER TorchVersion
    PyTorch version to install.

.PARAMETER AcceleratorVersion
    Accelerator version (e.g., "cpu", "cuda-12.8", "rocm-6.4").

.PARAMETER TransformersVersion
    Transformers library version to install.
#>
function Set-Conda {
    param(
        [string]$CondaDir,
        [string]$PythonVersion,
        [string]$CondaEnvName,
        [string]$OnnxRuntimeVersion,
        [string]$TorchVersion,
        [string]$AcceleratorVersion,
        [string]$TransformersVersion
    )

    Write-Host "Calling Set-Conda ${CondaDir} ${PythonVersion} ${CondaEnvName} ${OnnxRuntimeVersion} ${TorchVersion} ${AcceleratorVersion} ${TransformersVersion}"
    ${workspaceRootDir} = if (${env:WORKSPACE_ROOT_DIR}) { ${env:WORKSPACE_ROOT_DIR} } else { (Resolve-Path "${HERE}\..\..\").Path }

    ${condaBin} = "${CondaDir}\condabin\conda.bat"
    Write-Host "Creating conda environment ${CondaEnvName} with Python ${PythonVersion}..."
    # ``pip`` is requested explicitly because the conda-forge ``python`` package no
    # longer pulls it in by default; without it, downstream Install-Requirements /
    # Install-OnnxRuntime calls fail with ``pip.exe is not recognized``.
    & "${condaBin}" create --override-channels -c conda-forge -y -n ${CondaEnvName} "python=${PythonVersion}" pip
    if (${LASTEXITCODE} -ne 0) {
        Write-Error "Failed to create conda environment ${CondaEnvName}"
        exit 1
    }

    # This is redundant to the manual activation in test_kernel_build.ps1, but kept here for manual usage (not CI flow)
    Write-Host "Activating conda environment ${CondaEnvName}..."
    ${env:PATH} = "${env:CONDA_PREFIX}\Scripts;${env:CONDA_PREFIX}\Library\bin;${env:PATH}"
    ${env:CONDA_DEFAULT_ENV} = "${CondaEnvName}"
    ${env:CONDA_PREFIX} = "${CondaDir}\envs\${CondaEnvName}"

    # Safety net: if pip.exe is somehow missing from the freshly-created env (e.g.
    # a prebuilt CI image with a pre-existing env where pip was never installed),
    # install it via conda before any pip-based step runs. Mirrors the Linux
    # ``install_quark.sh`` set_conda safety net.
    ${pipExe} = "${env:CONDA_PREFIX}\Scripts\pip.exe"
    if (-not (Test-Path ${pipExe})) {
        Write-Host "[Set-Conda] pip.exe missing from ${env:CONDA_PREFIX}; installing it into the env."
        & "${condaBin}" install -y -n ${CondaEnvName} pip
        if (${LASTEXITCODE} -ne 0) {
            Write-Error "Failed to install pip into ${CondaEnvName}"
            exit 1
        }
    }

    # Install PyTorch first to ensure correct accelerator variant is selected
    # This must happen before other dependencies that may depend on PyTorch
    ${torchScript} = "${workspaceRootDir}\tools\ci\install_torch.ps1"

    Write-Host "Installing PyTorch ${TorchVersion} for ${AcceleratorVersion}..."
    & "${torchScript}" -TorchVersion ${TorchVersion} -AcceleratorVersion ${AcceleratorVersion} -CondaEnvName ${CondaEnvName} -WorkspaceRootDir ""
    if (${LASTEXITCODE} -ne 0) {
        Write-Error "Failed to install PyTorch"
        exit 1
    }

    # Install ONNX Runtime (must happen before other dependencies)
    # Skip installation if version is not provided
    if (-not [string]::IsNullOrEmpty(${OnnxRuntimeVersion})) {
        ${onnxScript} = "${workspaceRootDir}\tools\ci\install_onnxruntime.ps1"

        & "${onnxScript}" install_onnxruntime ${OnnxRuntimeVersion} ${AcceleratorVersion} ${PythonVersion} ${CondaEnvName} ${env:WORKSPACE_ROOT_DIR}
        if (${LASTEXITCODE} -ne 0) {
            Write-Error "Failed to install ONNXRuntime"
            exit 1
        }
    } else {
        Write-Host "onnxruntime_version not provided, skipping ONNXRuntime installation"
    }

    Write-Host "Installing requirements"
    Install-Requirements -TransformersVersion ${TransformersVersion}
    if (${LASTEXITCODE} -ne 0) {
        Write-Error "Failed to install requirements"
        exit 1
    }
}

<#
.SYNOPSIS
    Deactivates and removes a conda environment.

.DESCRIPTION
    Manually deactivates the conda environment by clearing PATH and CONDA_*
    environment variables, then removes the environment using conda env remove.
    Manual deactivation is necessary because conda deactivate doesn't work when
    the environment was activated manually (by setting PATH and CONDA_PREFIX).

.PARAMETER CondaDir
    Path to conda installation directory.

.PARAMETER CondaEnvName
    Name of the conda environment to remove.
#>
function Unset-Conda {
    param(
        [string]$CondaDir,
        [string]$CondaEnvName
    )

    Write-Host "Calling Unset-Conda ${CondaDir} ${CondaEnvName}"

    ${condaBin} = "${CondaDir}\condabin\conda.bat"

    # Check if environment exists before attempting removal
    ${envList} = & "${condaBin}" env list 2>&1
    if (${envList} -match "^${CondaEnvName}\s") {
        Write-Host "Deactivating conda environment ${CondaEnvName}..."
        # Manually deactivate by clearing environment variables (conda deactivate doesn't work
        # when environment was activated manually via PATH and CONDA_PREFIX)
        ${condaEnvPath} = "${CondaDir}\envs\${CondaEnvName}"
        ${condaEnvScripts} = "${condaEnvPath}\Scripts"
        ${condaEnvLibrary} = "${condaEnvPath}\Library\bin"

        # Remove conda environment paths from PATH
        if (${env:PATH} -like "*${condaEnvScripts}*") {
            ${env:PATH} = (${env:PATH} -split ';' | Where-Object { ${_} -ne ${condaEnvScripts} }) -join ';'
        }
        if (${env:PATH} -like "*${condaEnvLibrary}*") {
            ${env:PATH} = (${env:PATH} -split ';' | Where-Object { ${_} -ne ${condaEnvLibrary} }) -join ';'
        }

        # Clear CONDA environment variables
        if (${env:CONDA_PREFIX} -eq ${condaEnvPath}) {
            Remove-Item Env:\CONDA_PREFIX -ErrorAction SilentlyContinue
        }
        if (${env:CONDA_DEFAULT_ENV} -eq ${CondaEnvName}) {
            Remove-Item Env:\CONDA_DEFAULT_ENV -ErrorAction SilentlyContinue
        }

        Write-Host "Deactivated conda environment ${CondaEnvName}. Removing from conda..."
        & "${condaBin}" env remove -y -n ${CondaEnvName}
        if (${LASTEXITCODE} -ne 0) {
            Write-Error "Failed to remove conda environment ${CondaEnvName}"
            exit 1
        }
        Write-Host "Successfully removed conda environment ${CondaEnvName}"
    } else {
        Write-Host "Conda environment ${CondaEnvName} does not exist. Skipping deactivation and removal."
        exit 0
    }
}

<#
.SYNOPSIS
    Installs Python requirements and transformers library.

.DESCRIPTION
    Installs requirements.txt, setuptools, wheel, and
    a specific version of transformers. Uses pip from the activated conda
    environment (no fallback to system pip).

.PARAMETER TransformersVersion
    Transformers library version to install (e.g., "4.57").
#>
function Install-Requirements {
    param(
        [string]$TransformersVersion
    )

    Write-Host "Calling Install-Requirements ${TransformersVersion}"

    if (-not ${env:CONDA_PREFIX}) {
        Write-Error "CONDA_PREFIX is not set. Conda environment must be activated."
        exit 1
    }
    ${pipCmd} = "${env:CONDA_PREFIX}\Scripts\pip.exe"

    & "${pipCmd}" install -r requirements.txt
    if (${LASTEXITCODE} -ne 0) {
        Write-Error "Failed to install requirements.txt"
        exit 1
    }

    & "${pipCmd}" install build setuptools wheel
    if (${LASTEXITCODE} -ne 0) {
        Write-Error "Failed to install build setuptools wheel"
        exit 1
    }

    # Install specific transformers version from CI matrix
    if (-not [string]::IsNullOrEmpty(${TransformersVersion})) {
        Write-Host "Installing transformers==${TransformersVersion}..."
        & "${pipCmd}" install "transformers==${TransformersVersion}"
        if (${LASTEXITCODE} -ne 0) {
            Write-Error "Failed to install transformers==${TransformersVersion}"
            exit 1
        }
    } else {
        Write-Host "WARNING: transformers_version is not provided. Skipping transformers installation."
    }
}

<#
.SYNOPSIS
    Verifies that Quark can be imported successfully.

.DESCRIPTION
    Tests basic import of torch and quark modules to ensure installation
    was successful. Uses Python from the activated conda environment.
#>
function Verify-QuarkBasicImport {
    Write-Host "Calling Verify-QuarkBasicImport"

    # Get python path from conda environment (MUST use conda env python, no fallback)
    if (-not ${env:CONDA_PREFIX}) {
        Write-Error "CONDA_PREFIX is not set. Conda environment must be activated."
        exit 1
    }
    ${pythonCmd} = "${env:CONDA_PREFIX}\python.exe"

    Push-Location
    try {
        ${torchCheckCode} = @"
import torch
print(f'torch.cuda.is_available()={torch.cuda.is_available()}')
"@
        & "${pythonCmd}" -c ${torchCheckCode}
        if (${LASTEXITCODE} -ne 0) {
            Write-Error "Failed to import torch"
            exit 1
        }

        ${quarkCheckCode} = @"
import quark
print(f'quark.__version__={quark.__version__}')
"@
        & "${pythonCmd}" -c ${quarkCheckCode}
        if (${LASTEXITCODE} -ne 0) {
            Write-Error "Failed to import quark"
            exit 1
        }

        Write-Host "Quark basic import test passed."
    } finally {
        Pop-Location
    }
}

<#
.SYNOPSIS
    Verifies that Quark can be imported with kernel compilation.

.DESCRIPTION
    Tests import of quark.torch.kernel and quark.onnx.operators.custom_ops
    which triggers kernel compilation. Requires Visual Studio environment
    for C++ compilation. Uses Python from the activated conda environment.
#>
function Verify-QuarkImportWithKernelBuild {
    Write-Host "Calling Verify-QuarkImportWithKernelBuild"

    if (-not ${env:CONDA_PREFIX}) {
        Write-Error "CONDA_PREFIX is not set. Conda environment must be activated."
        exit 1
    }

    Push-Location
    try {
        ${pythonCmd} = "${env:CONDA_PREFIX}\python.exe"
        # Bare import passes even when the stable-ABI JIT silently failed
        # (loader swallows the exception and leaves kernel_ext=None) -- assert
        # the kernel actually loaded so wheel-packaging regressions fail here.
        ${kernelImportCode} = "import quark.torch.kernel; import quark.onnx.operators.custom_ops; from quark.torch.kernel.hw_emulation import extensions; assert extensions.kernel_ext is not None, 'hw_emulation kernel_ext is None -- kernel extension failed to load'"
        ${vsCommand} = "`"${pythonCmd}`" -c `"${kernelImportCode}`""
        Invoke-WithVisualStudio -Command ${vsCommand}

        Write-Host "Quark import with kernel build test passed."
    } finally {
        Pop-Location
    }
}

<#
.SYNOPSIS
    Detects PyTorch extension subdirectory for the current environment.

.DESCRIPTION
    Runs quark/common/utils/detect_pytorch_extension_dir.py to determine the PyTorch extension
    subdirectory based on Python version, CUDA/HIP version, and PyTorch version.
    This subdirectory is used to locate compiled kernel binaries.

.OUTPUTS
    String containing the extension subdirectory (e.g., "py312_cu128_cp312").
#>
function Detect-PytorchExtensionSubdir {
    Write-Host "Calling Detect-PytorchExtensionSubdir"

    if (-not ${env:CONDA_PREFIX}) {
        Write-Error "CONDA_PREFIX is not set. Conda environment must be activated."
        exit 1
    }
    ${pythonCmd} = "${env:CONDA_PREFIX}\python.exe"

    Write-Host "Python version: $(& "${pythonCmd}" --version)"
    ${cudaVersionCode} = @"
import torch
print(torch.version.cuda)
"@
    ${hipVersionCode} = @"
import torch
print(torch.version.hip)
"@
    Write-Host "CUDA version: $(& "${pythonCmd}" -c ${cudaVersionCode})"
    Write-Host "HIP version: $(& "${pythonCmd}" -c ${hipVersionCode})"

    ${workspaceRootDir} = if (${env:WORKSPACE_ROOT_DIR}) { ${env:WORKSPACE_ROOT_DIR} } else { (Resolve-Path "${HERE}\..\..\").Path }
    ${detectScript} = Join-Path ${workspaceRootDir} "quark\common\utils\detect_pytorch_extension_dir.py"
    if (-not (Test-Path ${detectScript})) {
        Write-Error "detect_pytorch_extension_dir.py not found at ${detectScript}"
        exit 1
    }

    ${output} = & "${pythonCmd}" "${detectScript}" 2>&1
    if (${LASTEXITCODE} -ne 0) {
        Write-Error "Python script failed to execute"
        Write-Error ${output}
        exit 1
    }

    ${extensionSubdir} = (${output} | Select-Object -Last 1).Trim()
    if ([string]::IsNullOrEmpty(${extensionSubdir})) {
        Write-Error "Failed to detect Pytorch's extension_subdir"
        exit 1
    }

    Write-Host "Detected Pytorch extension_subdir: ${extensionSubdir}"
    return ${extensionSubdir}
}

<#
.SYNOPSIS
    Verifies that kernel binaries exist after compilation.

.DESCRIPTION
    Checks for existence of compiled kernel binaries:
    - kernel_ext.lib is always checked.
    - On PyTorch >= 2.10: stable-ABI library (legacy is built lazily).
    - On PyTorch < 2.10: custom_ops.dll (and custom_ops_gpu.dll if nvidia-smi).
    The extension subdirectory can be provided or auto-detected.

.PARAMETER ExtensionSubdir
    PyTorch extension subdirectory (e.g., "py312_cu128_cp312").
    If empty, will be auto-detected using Detect-PytorchExtensionSubdir.
#>
function Check-KernelBinaries {
    param(
        [string]$ExtensionSubdir = ""
    )

    Write-Host "Calling Check-KernelBinaries ${ExtensionSubdir}"

    # Auto-detect extension subdirectory if not provided
    if ([string]::IsNullOrEmpty(${ExtensionSubdir})) {
        Write-Host "extension_subdir not provided, auto-detecting..."
        ${detectedSubdir} = Detect-PytorchExtensionSubdir
        if (${LASTEXITCODE} -ne 0 -or [string]::IsNullOrEmpty(${detectedSubdir})) {
            Write-Error "Failed to detect Pytorch's extension_subdir"
            exit 1
        }
        ${extensionSubdir} = ${detectedSubdir}
        Write-Host "Auto-detected extension_subdir: ${extensionSubdir}"
    } else {
        Write-Host "Using provided extension_subdir: ${ExtensionSubdir}"
        ${extensionSubdir} = ${ExtensionSubdir}
    }

    ${torchExtensionsDir} = "${env:LocalAppData}\torch_extensions\"
    # Uncomment to list the contents of the torch_extensions directory
    # Write-Host "Listing the contents of the torch_extensions directory at ${torchExtensionsDir}..."
    # Get-ChildItem -Path ${torchExtensionsDir} -Recurse -ErrorAction SilentlyContinue | Format-Table

    # PyTorch >= 2.10 produces the stable-ABI build; older torch produces the
    # legacy ``kernel_ext``. Detect via the cache to avoid re-invoking Python
    # right after Invoke-WithVisualStudio (env-pollution risk).
    ${stableAbiLib} = "${torchExtensionsDir}\torch_extensions\Cache\${extensionSubdir}\quark_hw_emulation_stable_abi\quark_hw_emulation_stable_abi.lib"
    ${kernelExtLib} = "${torchExtensionsDir}\torch_extensions\Cache\${extensionSubdir}\kernel_ext\kernel_ext.lib"
    if (Test-Path ${stableAbiLib}) {
        Check-FileExists ${stableAbiLib}
        if (${LASTEXITCODE} -ne 0) {
            exit 1
        }
    } else {
        Check-FileExists ${kernelExtLib}
        if (${LASTEXITCODE} -ne 0) {
            exit 1
        }
    }

    # Probe torch version directly: importing ``quark.onnx`` has logging
    # side effects we don't want in CI step output. Mirrors ``torch_supports_stable_abi``.
    ${pythonCmd} = "${env:CONDA_PREFIX}\python.exe"
    ${supportsStableAbi} = (& "${pythonCmd}" -c "import torch; v = torch.__version__.split('+', 1)[0].split('.'); print((int(v[0]), int(v[1])) >= (2, 10))" 2>$null) | Out-String
    ${supportsStableAbi} = ${supportsStableAbi}.Trim()
    Write-Host "PyTorch supports stable-ABI custom ops: ${supportsStableAbi}"

    ${customOpsDllDir} = "${torchExtensionsDir}\torch_extensions\Cache\${extensionSubdir}\custom_ops"
    Check-FileExists "${customOpsDllDir}\custom_ops.dll"
    if (${LASTEXITCODE} -ne 0) {
        exit 1
    }

    # GPU kernel binaries are checked only if nvidia-smi is available and succeeds
    # Note: ROCm support on Windows is not yet enabled
    ${nvidiaSmiCmd} = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if (${nvidiaSmiCmd}) {
        & nvidia-smi 2>&1 | Out-Null
        if (${LASTEXITCODE} -eq 0) {
            ${customOpsGpuDll} = "${torchExtensionsDir}\torch_extensions\Cache\${extensionSubdir}\custom_ops\custom_ops_gpu.dll"
            Check-FileExists ${customOpsGpuDll}
            if (${LASTEXITCODE} -ne 0) {
                exit 1
            }
        }
    }

    if (${supportsStableAbi} -eq "True") {
        ${stableAbiDir} = "${torchExtensionsDir}\torch_extensions\Cache\${extensionSubdir}\quark_custom_ops_stable_abi"
        ${stableAbiLib} = Get-ChildItem -Path ${stableAbiDir} -Filter "quark_custom_ops_stable_abi.*" -ErrorAction SilentlyContinue | Select-Object -First 1
        if (-not ${stableAbiLib}) {
            Write-Error "NOT found stable-ABI custom ops library at ${stableAbiDir}"
            exit 1
        }
        Write-Host "found stable-ABI custom ops library at $(${stableAbiLib}.FullName)"

        # Test-only artifact — must NOT exist after a bare ``import quark.onnx``.
        ${torchLegacyDll} = "${torchExtensionsDir}\torch_extensions\Cache\${extensionSubdir}\custom_ops_torch_legacy\custom_ops_torch_legacy.dll"
        if (Test-Path ${torchLegacyDll}) {
            Write-Error "UNEXPECTED custom_ops_torch_legacy.dll present after import-time build"
            exit 1
        }
    }
}

<#
.SYNOPSIS
    Cleans PyTorch extensions cache directory.

.DESCRIPTION
    Removes the torch_extensions cache directory to ensure a clean build
    state. This directory contains compiled kernel binaries and is located
    at %LocalAppData%\torch_extensions\.
#>
function Clean-QuarkTorchExtensionsCache {
    Write-Host "Calling Clean-QuarkTorchExtensionsCache"

    ${torchExtensionsDir} = "${env:LocalAppData}\torch_extensions\"
    # Uncomment to list the contents of the torch_extensions directory
    # Write-Host "Listing the contents of the torch_extensions directory at ${torchExtensionsDir}..."
    # Get-ChildItem -Path ${torchExtensionsDir} -Recurse -ErrorAction SilentlyContinue | Format-Table

    Write-Host "Cleaning the Quark's torch_extensions directory at ${torchExtensionsDir}..."
    Delete-FolderIfExists ${torchExtensionsDir}
}

<#
.SYNOPSIS
    Deletes a file if it exists.

.PARAMETER FilePath
    Path to the file to delete.
#>
function Delete-FileIfExists {
    param([string]$FilePath)

    Write-Host "Calling Delete-FileIfExists ${FilePath}"

    if (Test-Path ${FilePath}) {
        Write-Host "Deleting the file ${FilePath}..."
        Remove-Item ${FilePath} -Force -Recurse -ErrorAction SilentlyContinue
    } else {
        Write-Host "The file ${FilePath} does not exist. Skipping deletion."
    }
}

<#
.SYNOPSIS
    Deletes a folder if it exists.

.PARAMETER FolderPath
    Path to the folder to delete.
#>
function Delete-FolderIfExists {
    param([string]$FolderPath)

    Write-Host "Calling Delete-FolderIfExists ${FolderPath}"

    if (Test-Path ${FolderPath}) {
        Write-Host "Deleting the folder ${FolderPath}..."
        Remove-Item ${FolderPath} -Force -Recurse -ErrorAction SilentlyContinue
    } else {
        Write-Host "The folder ${FolderPath} does not exist. Skipping deletion."
    }
}

<#
.SYNOPSIS
    Checks if a file exists and exits with error if not found.

.PARAMETER FilePath
    Path to the file to check.
#>
function Check-FileExists {
    param([string]$FilePath)

    Write-Host "Calling Check-FileExists ${FilePath}"

    if (-not (Test-Path ${FilePath})) {
        Write-Error "The file ${FilePath} does not exist."
        exit 1
    } else {
        Write-Host "The file ${FilePath} exists."
    }
}

<#
.SYNOPSIS
    Installs Quark from the current source directory.

.DESCRIPTION
    Installs Quark either in editable mode (pip install -e .) or as a wheel
    package (build wheel then install). Requires Visual Studio environment
    for C++ compilation. Uses Python and pip from the activated conda environment.

.PARAMETER EditableBuild
    If "1", "true", or "yes", installs in editable mode. Otherwise builds wheel.
#>
function Install-QuarkFromCurrentSrc {
    param(
        [string]$EditableBuild = ""
    )

    Write-Host "Calling Install-QuarkFromCurrentSrc ${EditableBuild}"

    ${editableBuildLower} = ${EditableBuild}.ToLower().Trim()
    ${isEditable} = ${editableBuildLower} -in @("1", "true", "yes")

    # Determine workspace directory and set up build environment
    ${workspaceDir} = if (${env:WORKSPACE_ROOT_DIR}) { ${env:WORKSPACE_ROOT_DIR} } else { (Resolve-Path "${HERE}\..\..\").Path }
    Set-Location ${workspaceDir}

    if (-not (Test-Path ${VS_VCVARS_PATH})) {
        Write-Error "Visual Studio vcvars batch file not found at ${VS_VCVARS_PATH}"
        exit 1
    }

    if (-not ${env:CONDA_PREFIX}) {
        Write-Error "CONDA_PREFIX is not set. Conda environment must be activated."
        exit 1
    }
    ${pythonCmd} = "${env:CONDA_PREFIX}\python.exe"
    ${pipCmd} = "${env:CONDA_PREFIX}\Scripts\pip.exe"

    # Install Quark in editable or wheel mode (both require Visual Studio for C++ compilation)
    if (${isEditable}) {
        Write-Host "Installing quark in editable mode"
        ${vsCommand} = "`"${pipCmd}`" install -e ."
        Invoke-WithVisualStudio -Command ${vsCommand}
        Write-Host "Quark installed in editable mode"
    } else {
        Write-Host "Installing quark in package mode"
        # Build wheel package
        ${vsCommand} = "`"${pythonCmd}`" -m build --sdist --wheel --outdir output_whl"
        Invoke-WithVisualStudio -Command ${vsCommand}

        # Find and install the built wheel
        ${wheelFiles} = Get-ChildItem -Path "output_whl\*.whl" -ErrorAction SilentlyContinue
        if (${wheelFiles}.Count -eq 0) {
            Write-Error "No wheel package found in output_whl directory"
            exit 1
        }

        ${wheelPath} = ${wheelFiles}[0].FullName
        ${vsCommand} = "`"${pipCmd}`" install `"${wheelPath}`""
        Invoke-WithVisualStudio -Command ${vsCommand}
        Write-Host "Quark installed in package mode"
    }

    # Set QUARK_SITE_PACKAGES_DIRECTORY environment variable for locating installed packages
    ${sitePackagesCode} = @"
import site
print(site.getsitepackages()[0])
"@
    ${sitePackages} = & "${pythonCmd}" -c ${sitePackagesCode}
    if (${LASTEXITCODE} -ne 0) {
        Write-Error "Failed to get site-packages directory"
        exit 1
    }
    ${env:QUARK_SITE_PACKAGES_DIRECTORY} = "${sitePackages}\lib\site-packages"
    Write-Host "Setting QUARK_SITE_PACKAGES_DIRECTORY=${env:QUARK_SITE_PACKAGES_DIRECTORY} env var"
}

# Main execution
try {
    switch (${FunctionName}.ToLower()) {
        "set_conda" {
            Set-Conda -CondaDir ${Arguments}[0] -PythonVersion ${Arguments}[1] -CondaEnvName ${Arguments}[2] -OnnxRuntimeVersion ${Arguments}[3] -TorchVersion ${Arguments}[4] -AcceleratorVersion ${Arguments}[5] -TransformersVersion ${Arguments}[6]
        }
        "unset_conda" {
            Unset-Conda -CondaDir ${Arguments}[0] -CondaEnvName ${Arguments}[1]
        }
        "install_requirements" {
            Install-Requirements -TransformersVersion ${Arguments}[0]
        }
        "verify_quark_basic_import" {
            Verify-QuarkBasicImport
        }
        "verify_quark_import_with_kernel_build" {
            Verify-QuarkImportWithKernelBuild
        }
        "detect_pytorch_extension_subdir" {
            ${result} = Detect-PytorchExtensionSubdir
            Write-Output ${result}
        }
        "check_kernel_binaries" {
            ${extensionSubdirArg} = if (${Arguments}.Count -gt 0) {
                ${Arguments}[0]
            } else {
                ""
            }
            Check-KernelBinaries -ExtensionSubdir ${extensionSubdirArg}
        }
        "clean_quark_torch_extensions_cache" {
            Clean-QuarkTorchExtensionsCache
        }
        "install_quark_from_current_src" {
            Install-QuarkFromCurrentSrc -EditableBuild ${Arguments}[0]
        }
        default {
            Write-Error "Unknown function: ${FunctionName}"
            exit 1
        }
    }
} catch {
    Write-Error ${_}.Exception.Message
    exit 1
}
