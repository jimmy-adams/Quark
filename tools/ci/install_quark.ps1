#
# Copyright (C) 2025 - 2026, Advanced Micro Devices, Inc. All rights reserved.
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
#   - find_precompiled_setuptools_ext: Locate pre-compiled setuptools _C extension for a module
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

    # DISTUTILS_USE_SDK=1 tells distutils/setuptools that the VC env is already
    # set up by vcvars and must NOT be re-activated. Without it, torch's
    # cpp_extension._check_abi raises UserWarning when it sees vcvars-set
    # VS_INCLUDE / VCToolsInstallDir without DISTUTILS_USE_SDK -- and under
    # ``python -m build`` (isolated PEP 517 build env) that warning escalates
    # to a hard build_wheel failure. Set inside the cmd subshell so it's scoped
    # to the wrapped command and never leaks to the parent PowerShell.
    & cmd /c "`"${VS_VCVARS_PATH}`" && set DISTUTILS_USE_SDK=1 && ${Command}"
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
    ${envDir} = "${CondaDir}\envs\${CondaEnvName}"

    # All conda env operations below use ``--prefix "${envDir}"`` instead of
    # ``-n ${CondaEnvName}``. ``-n`` resolves the env path via the *current
    # user*'s ``envs_dirs`` config, which differs between runners: the V100
    # runner's GH Actions service runs as ``z1aieinfra`` and resolves envs
    # under ``${CondaDir}\envs\``, but the CPU-Only runner's service runs as
    # ``NetworkService`` and resolves envs under
    # ``C:\Windows\ServiceProfiles\NetworkService\Miniforge3\envs\``. That
    # mismatch made ``conda create -n`` put the env in NetworkService's home
    # while the rest of the script (incl. ``CONDA_PREFIX`` below) assumed
    # ``${CondaDir}\envs\``, surfacing as ``...\Scripts\pip.exe is not
    # recognized``. ``--prefix`` forces a consistent, explicit location.

    # Self-heal stale envs left behind by a previous CI run that crashed
    # before its ``Clean environment`` step finished. In that state the env
    # directory still exists with conda's metadata claiming packages (e.g.
    # ``pip``) are installed, but on-disk launchers (e.g. ``Scripts\pip.exe``)
    # may already be gone. ``conda create -y`` does NOT recreate in that
    # case, so subsequent steps fail. Force-remove first to guarantee a
    # clean state. Persistent-runner-only concern; no-op on a fresh image.
    if (Test-Path ${envDir}) {
        Write-Host "[Set-Conda] Pre-existing env at ${envDir}; force-removing for a clean state."
        & "${condaBin}" env remove -y --prefix "${envDir}" 2>&1 | Out-Null
        if (Test-Path ${envDir}) {
            Remove-Item -Recurse -Force ${envDir} -ErrorAction SilentlyContinue
        }
    }

    Write-Host "Creating conda environment at ${envDir} with Python ${PythonVersion}..."
    # ``pip`` is requested explicitly because the conda-forge ``python`` package no
    # longer pulls it in by default; without it, downstream Install-Requirements /
    # Install-OnnxRuntime calls fail with ``pip.exe is not recognized``.
    & "${condaBin}" create --override-channels -c conda-forge -y --prefix "${envDir}" "python=${PythonVersion}" pip
    if (${LASTEXITCODE} -ne 0) {
        Write-Error "Failed to create conda environment at ${envDir}"
        exit 1
    }

    # This is redundant to the manual activation in test_kernel_build.ps1, but kept here for manual usage (not CI flow)
    Write-Host "Activating conda environment ${CondaEnvName} at ${envDir}..."
    ${env:PATH} = "${envDir}\Scripts;${envDir}\Library\bin;${env:PATH}"
    ${env:CONDA_DEFAULT_ENV} = "${CondaEnvName}"
    ${env:CONDA_PREFIX} = "${envDir}"

    # Safety net: if pip.exe is somehow missing from the freshly-created env (e.g.
    # a prebuilt CI image with a pre-existing env where pip was never installed),
    # install it via conda before any pip-based step runs. Mirrors the Linux
    # ``install_quark.sh`` set_conda safety net.
    ${pipExe} = "${envDir}\Scripts\pip.exe"
    if (-not (Test-Path ${pipExe})) {
        Write-Host "[Set-Conda] pip.exe missing from ${envDir}; installing it into the env."
        & "${condaBin}" install -y --prefix "${envDir}" pip
        if (${LASTEXITCODE} -ne 0) {
            Write-Error "Failed to install pip into ${envDir}"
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
    ${condaEnvPath} = "${CondaDir}\envs\${CondaEnvName}"

    # Use ``Test-Path`` on the explicit env directory rather than parsing
    # ``conda env list``. The previous ``-match "^${CondaEnvName}\s"`` check
    # never matched in practice because ``conda env list`` does not put the
    # env name at the start of a line (the listing starts with header
    # comments and each row is whitespace-prefixed), so this branch silently
    # skipped removal and leaked stale envs. Checking the directory directly
    # also matches the location written by ``Set-Conda`` (``--prefix``),
    # avoiding ``envs_dirs`` lookup mismatches on service-account runners.
    if (Test-Path ${condaEnvPath}) {
        Write-Host "Deactivating conda environment ${CondaEnvName}..."
        # Manually deactivate by clearing environment variables (conda deactivate doesn't work
        # when environment was activated manually via PATH and CONDA_PREFIX)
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
        # ``--prefix`` (paired with ``Set-Conda``'s create) ensures conda
        # operates on the exact path regardless of the current user's
        # ``envs_dirs`` config. Fall back to ``Remove-Item`` to clear any
        # leftover files if conda's own removal exits non-zero.
        & "${condaBin}" env remove -y --prefix "${condaEnvPath}" 2>&1
        if ((${LASTEXITCODE} -ne 0) -or (Test-Path ${condaEnvPath})) {
            Write-Host "conda env remove did not fully clean ${condaEnvPath}; falling back to filesystem delete."
            Remove-Item -Recurse -Force ${condaEnvPath} -ErrorAction SilentlyContinue
        }
        if (Test-Path ${condaEnvPath}) {
            Write-Error "Failed to remove conda environment ${CondaEnvName} at ${condaEnvPath}"
            exit 1
        }
        Write-Host "Successfully removed conda environment ${CondaEnvName}"
    } else {
        Write-Host "Conda environment ${CondaEnvName} does not exist at ${condaEnvPath}. Skipping deactivation and removal."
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

function Find-PrecompiledSetuptoolsExt {
    param([string]$Module)

    if (-not ${env:CONDA_PREFIX}) {
        Write-Error "CONDA_PREFIX is not set. Conda environment must be activated."
        exit 1
    }
    ${pythonCmd} = "${env:CONDA_PREFIX}\python.exe"

    ${pythonCode} = @"
import importlib, pathlib
from quark.common import torch_cpp_ext
m = importlib.import_module('${Module}')
p = pathlib.Path(*'${Module}'.split('.'))
r = torch_cpp_ext.find_setuptools_extension(pathlib.Path(m.__file__).parent, p)
print(r or '')
"@
    ${result} = (& "${pythonCmd}" -c ${pythonCode} 2>$null) | Out-String
    # Python exit code is intentionally ignored here (2>$null + "no result" is a
    # legitimate fallback path); reset $LASTEXITCODE so a non-zero leak doesn't
    # poison the downstream Check-FileExists / $LASTEXITCODE guards in
    # Check-KernelBinaries (those guards check the *cmdlet* state, but PS
    # functions don't reset $LASTEXITCODE on their own).
    $global:LASTEXITCODE = 0
    return ${result}.Trim()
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

    ${pythonCmd} = "${env:CONDA_PREFIX}\python.exe"
    ${hwEmulationSetuptoolsExt} = Find-PrecompiledSetuptoolsExt -Module "quark.torch.kernel.hw_emulation"
    ${stableAbiLib} = "${torchExtensionsDir}\torch_extensions\Cache\${extensionSubdir}\quark_hw_emulation_stable_abi\quark_hw_emulation_stable_abi.lib"
    ${kernelExtLib} = "${torchExtensionsDir}\torch_extensions\Cache\${extensionSubdir}\kernel_ext\kernel_ext.lib"
    if (-not [string]::IsNullOrEmpty(${hwEmulationSetuptoolsExt})) {
        Write-Host "found hw_emulation setuptools _C extension at ${hwEmulationSetuptoolsExt}"
    } elseif (Test-Path ${stableAbiLib}) {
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
    ${supportsStableAbi} = (& "${pythonCmd}" -c "import torch; v = torch.__version__.split('+', 1)[0].split('.'); print((int(v[0]), int(v[1])) >= (2, 10))" 2>$null) | Out-String
    ${supportsStableAbi} = ${supportsStableAbi}.Trim()
    Write-Host "PyTorch supports stable-ABI custom ops: ${supportsStableAbi}"

    ${customOpsDllDir} = "${torchExtensionsDir}\torch_extensions\Cache\${extensionSubdir}\custom_ops"

    if (${supportsStableAbi} -eq "True") {
        ${customOpsSetuptoolsExt} = Find-PrecompiledSetuptoolsExt -Module "quark.onnx.operators.custom_ops"
        if (-not [string]::IsNullOrEmpty(${customOpsSetuptoolsExt})) {
            Write-Host "found ONNX custom_ops setuptools _C extension at ${customOpsSetuptoolsExt}"
        } else {
            ${stableAbiDir} = "${torchExtensionsDir}\torch_extensions\Cache\${extensionSubdir}\quark_custom_ops_stable_abi"
            ${stableAbiLib} = Get-ChildItem -Path ${stableAbiDir} -Filter "quark_custom_ops_stable_abi.*" -ErrorAction SilentlyContinue | Select-Object -First 1
            if (-not ${stableAbiLib}) {
                Write-Error "NOT found pre-compiled setuptools _C extension nor stable-ABI custom ops library at ${stableAbiDir}"
                exit 1
            }
            Write-Host "found stable-ABI custom ops library at $(${stableAbiLib}.FullName)"
        }

        # Test-only artifact — must NOT exist after a bare ``import quark.onnx``.
        ${torchLegacyDll} = "${torchExtensionsDir}\torch_extensions\Cache\${extensionSubdir}\custom_ops_torch_legacy\custom_ops_torch_legacy.dll"
        if (Test-Path ${torchLegacyDll}) {
            Write-Error "UNEXPECTED custom_ops_torch_legacy.dll present after import-time build"
            exit 1
        }
    } else {
        Check-FileExists "${customOpsDllDir}\custom_ops.dll"
        if (${LASTEXITCODE} -ne 0) {
            exit 1
        }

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

    # Diagnostic: on the V100 persistent runner we have seen
    # ``FileNotFoundError`` for ``...\Quark\Quark\quark\version.txt`` *with
    # the absolute path already resolved correctly by setup.py's ``__file__``
    # anchor* — meaning the file is genuinely missing on disk after
    # checkout, not a CWD bug. Dump enough state here to disambiguate
    # (checkout dropped it / a previous run mutated the workspace / git
    # tracking issue) without needing SSH access to the runner. Cheap on
    # success, invaluable on failure.
    Write-Host "===== Workspace diagnostic dump (pre-build) ====="
    Write-Host "[diag] workspaceDir=${workspaceDir}"
    Write-Host "[diag] PWD=$(Get-Location)"
    Write-Host "[diag] quark\version.txt exists? $(Test-Path "${workspaceDir}\quark\version.txt")"
    Write-Host "[diag] quark\ exists? $(Test-Path "${workspaceDir}\quark")"
    Write-Host "[diag] setup.py exists? $(Test-Path "${workspaceDir}\setup.py")"
    Write-Host "[diag] requirements.txt exists? $(Test-Path "${workspaceDir}\requirements.txt")"
    Write-Host "[diag] pyproject.toml exists? $(Test-Path "${workspaceDir}\pyproject.toml")"
    Write-Host "[diag] ---- top-level workspace listing ----"
    Get-ChildItem -Force "${workspaceDir}" -ErrorAction SilentlyContinue | Select-Object Mode, Length, Name | Format-Table -AutoSize | Out-String | Write-Host
    Write-Host "[diag] ---- quark/ subdir listing (top 40) ----"
    if (Test-Path "${workspaceDir}\quark") {
        Get-ChildItem -Force "${workspaceDir}\quark" -ErrorAction SilentlyContinue | Select-Object -First 40 Mode, Length, Name | Format-Table -AutoSize | Out-String | Write-Host
    } else {
        Write-Host "[diag] (quark/ directory does not exist)"
    }
    Write-Host "[diag] ---- git status (porcelain, first 30 lines) ----"
    & cmd /c "cd /d `"${workspaceDir}`" && git status --porcelain=v1 2>&1" | Select-Object -First 30 | Out-String | Write-Host
    Write-Host "[diag] ---- git ls-files quark/version.txt ----"
    & cmd /c "cd /d `"${workspaceDir}`" && git ls-files quark/version.txt 2>&1" | Out-String | Write-Host
    Write-Host "[diag] ---- git HEAD ----"
    & cmd /c "cd /d `"${workspaceDir}`" && git rev-parse HEAD 2>&1 && git log -1 --oneline 2>&1" | Out-String | Write-Host
    Write-Host "[diag] ---- sparse-checkout state ----"
    & cmd /c "cd /d `"${workspaceDir}`" && git config --get core.sparseCheckout 2>&1" | Out-String | Write-Host
    if (Test-Path "${workspaceDir}\.git\info\sparse-checkout") {
        Write-Host "[diag] .git/info/sparse-checkout PRESENT, contents:"
        Get-Content "${workspaceDir}\.git\info\sparse-checkout" -ErrorAction SilentlyContinue | Out-String | Write-Host
    } else {
        Write-Host "[diag] .git/info/sparse-checkout absent"
    }
    Write-Host "===== End diagnostic dump ====="

    # Self-heal sparse-checkout state leaked from a prior job on this
    # self-hosted runner. ``actions/checkout@v4`` on persistent runners
    # silently honors a pre-existing ``.git/info/sparse-checkout`` left
    # by a previous job (potentially from another workflow or even
    # another repo on the same runner), so ``quark/`` and other tracked
    # top-level dirs end up missing from the working tree even though
    # ``git status`` is clean. ``git sparse-checkout disable`` clears
    # ``core.sparseCheckout``, removes ``.git/info/sparse-checkout``,
    # AND restores every tracked file to its HEAD state in one shot.
    # Safe to run unconditionally (no-op when sparse-checkout is not
    # active), but guarded on the symptom to keep the happy-path log
    # noise-free.
    if (-not (Test-Path "${workspaceDir}\quark\version.txt")) {
        Write-Host "[fix] quark/version.txt missing -> 'git sparse-checkout disable' to undo persistent runner state..."
        & cmd /c "cd /d `"${workspaceDir}`" && git sparse-checkout disable 2>&1" | Out-String | Write-Host
        # Belt-and-suspenders: if files are still missing (e.g. they
        # were deleted in the working tree without sparse-checkout being
        # the cause), force-restore everything tracked at HEAD.
        if (-not (Test-Path "${workspaceDir}\quark\version.txt")) {
            Write-Host "[fix] still missing -> 'git checkout HEAD -- .' to force-restore tracked files..."
            & cmd /c "cd /d `"${workspaceDir}`" && git checkout HEAD -- . 2>&1" | Out-String | Write-Host
        }
        Write-Host "[fix] post-fix: quark/version.txt exists? $(Test-Path "${workspaceDir}\quark\version.txt")"
        Write-Host "[fix] post-fix: quark/ exists? $(Test-Path "${workspaceDir}\quark")"
        if (-not (Test-Path "${workspaceDir}\quark\version.txt")) {
            Write-Error "Workspace recovery failed: quark/version.txt still missing after sparse-checkout disable + git checkout. Aborting before build."
            exit 1
        }
    }

    # Fail fast if install_torch.ps1 hasn't run yet -- setup.py reads torch
    # from this env directly under --no-build-isolation.
    & "${pythonCmd}" -c "import torch" 2>$null
    if (${LASTEXITCODE} -ne 0) {
        Write-Error "torch is not importable; install_torch.ps1 must run first"
        exit 1
    }

    # protobuf-protoc-bin / mypy-protobuf are PEP 517 build-system requires
    # (see pyproject.toml); --no-(build-)isolation skips pip's auto-install of
    # those, so they must already be in the active env. Installed here (not in
    # Set-Conda) to avoid pulling types-protobuf into the lint env, where it
    # would shadow mypy's protobuf stubs and surface latent quark.onnx errors.
    & "${pipCmd}" install "protobuf-protoc-bin==31.1" mypy-protobuf
    if (${LASTEXITCODE} -ne 0) {
        Write-Error "Failed to install protobuf-protoc-bin mypy-protobuf"
        exit 1
    }

    # Editable or wheel install (both require Visual Studio for C++ compilation).
    # --no-build-isolation / --no-isolation: reuse the env's torch instead of
    # re-downloading it into pip's isolated build env (faster + ensures we test
    # the exact torch install_torch.ps1 resolved).
    # Every command run through ``Invoke-WithVisualStudio`` is prefixed with
    # ``cd /d "${workspaceDir}"`` because ``vcvarsx86_amd64.bat`` (sourced by
    # that helper) changes the working directory to the VS install tree as a
    # side effect. Without re-anchoring CWD here, ``python -m build`` and
    # ``pip install -e .`` would run from the VS dir, so relative paths in
    # ``setup.py`` (``open("quark/version.txt")``, ``read_requirements()``,
    # etc.) would fail with ``FileNotFoundError: 'quark/version.txt'``. The
    # Linux equivalent (``install_quark.sh::install_quark_from_current_src``)
    # passes ``.`` as srcdir explicitly, so this is Windows-specific.
    if (${isEditable}) {
        Write-Host "Installing quark in editable mode from ${workspaceDir}"
        ${vsCommand} = "cd /d `"${workspaceDir}`" && `"${pipCmd}`" install --no-build-isolation -e ."
        Invoke-WithVisualStudio -Command ${vsCommand}
        Write-Host "Quark installed in editable mode"
    } else {
        Write-Host "Installing quark in package mode from ${workspaceDir}"
        # Build wheel package. ``${workspaceDir}`` is also passed as the
        # explicit positional srcdir and as an absolute outdir, so this works
        # even if the ``cd /d`` above were ever removed.
        ${vsCommand} = "cd /d `"${workspaceDir}`" && `"${pythonCmd}`" -m build `"${workspaceDir}`" --no-isolation --sdist --wheel --outdir `"${workspaceDir}\output_whl`""
        Invoke-WithVisualStudio -Command ${vsCommand}

        # Find and install the built wheel
        ${wheelFiles} = Get-ChildItem -Path "${workspaceDir}\output_whl\*.whl" -ErrorAction SilentlyContinue
        if (${wheelFiles}.Count -eq 0) {
            Write-Error "No wheel package found in ${workspaceDir}\output_whl directory"
            exit 1
        }

        ${wheelPath} = ${wheelFiles}[0].FullName
        # ``pip install <abs-path>`` does not depend on CWD, but keep the
        # ``cd /d`` for consistency and to prevent stray relative-path bugs
        # in future edits.
        ${vsCommand} = "cd /d `"${workspaceDir}`" && `"${pipCmd}`" install `"${wheelPath}`""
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
