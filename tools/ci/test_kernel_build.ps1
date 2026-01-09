#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# test_kernel_build.ps1 - Main script for testing Quark kernel compilation on Windows
#
# This script orchestrates the complete kernel build and test process:
# 1. Creates and activates conda environment with dependencies
# 2. Installs Quark from source
# 3. Verifies basic imports
# 4. Triggers kernel compilation via imports
# 5. Verifies compiled kernel binaries exist
# 6. Cleans up conda environment
#
# Usage:
#   .\test_kernel_build.ps1 -CondaDir <path> -WorkspaceRootDir <path> `
#     -CondaEnvName <name> -PythonVersion <version> -OnnxRuntimeVersion <version> `
#     -TorchVersion <version> -AcceleratorVersion <type> -TransformersVersion <version> `
#     [-ExtensionSubdir <subdir>]
#

param(
    [Parameter(Mandatory=$true)]
    [string]$CondaDir,

    [Parameter(Mandatory=$true)]
    [string]$WorkspaceRootDir,

    [Parameter(Mandatory=$true)]
    [string]$CondaEnvName,

    [Parameter(Mandatory=$true)]
    [string]$PythonVersion,

    [Parameter(Mandatory=$true)]
    [string]$OnnxRuntimeVersion,

    [Parameter(Mandatory=$true)]
    [string]$TorchVersion,

    [Parameter(Mandatory=$true)]
    [string]$AcceleratorVersion,

    [Parameter(Mandatory=$true)]
    [string]$TransformersVersion,

    [Parameter(Mandatory=$false)]
    [string]$ExtensionSubdir = ""
)

${ErrorActionPreference} = "Stop"

${HERE} = Split-Path -Parent ${MyInvocation}.MyCommand.Path
${env:WORKSPACE_ROOT_DIR} = ${WorkspaceRootDir}
${env:PYTHON_VERSION} = ${PythonVersion}

if ([string]::IsNullOrEmpty(${ExtensionSubdir})) {
    Write-Host "extension_subdir: (will be auto-detected)"
} else {
    Write-Host "extension_subdir: ${ExtensionSubdir}"
}

# Step 1: Create and activate conda environment with all dependencies
& "${HERE}\install_quark.ps1" set_conda ${CondaDir} ${PythonVersion} ${CondaEnvName} ${OnnxRuntimeVersion} ${TorchVersion} ${AcceleratorVersion} ${TransformersVersion}
if (${LASTEXITCODE} -ne 0) {
    Write-Error "Failed to set up conda environment"
    exit 1
}

# Manually activate conda environment in this (parent) script's scope to persist across all subsequent (child) calls
# This ensures PATH and CONDA_* vars are set
${env:PATH} = "${env:CONDA_PREFIX}\Scripts;${env:CONDA_PREFIX}\Library\bin;${env:PATH}"
${env:CONDA_DEFAULT_ENV} = "${CondaEnvName}"
${env:CONDA_PREFIX} = "${CondaDir}\envs\${CondaEnvName}"
${pythonCmd} = "${env:CONDA_PREFIX}\python.exe"

# Step 2: Select GPU(s) for CUDA_VISIBLE_DEVICES (if running on GPU hardware)
# Note: This is typically done in the GitHub Actions workflow, but kept here for local testing
Write-Host "Selects GPU(s) for CUDA_VISIBLE_DEVICES"
${ids} = & "${pythonCmd}" "${workspaceRootDir}\.github\scripts\select_gpus.py" --required-gpus 1 --action generate_gpu_ids
Write-Host "Selected GPU IDs: ${ids}"
${env:CUDA_VISIBLE_DEVICES} = ${ids}

# Step 3: Print CUDA or ROCm version from torch (for verification)
# Use PowerShell here-string to avoid quote escaping issues
${pythonCode} = @"
import torch
if hasattr(torch.version, 'cuda') and torch.version.cuda:
    print(f'CUDA version: {torch.version.cuda}')
elif hasattr(torch.version, 'hip') and torch.version.hip:
    print(f'ROCm version: {torch.version.hip}')
else:
    print('None')
"@
& "${pythonCmd}" -c ${pythonCode}
if (${LASTEXITCODE} -ne 0) {
    Write-Error "Failed to check CUDA/ROCm version"
    exit 1
}

# Step 4: Install Quark from source (builds wheel package)
& "${HERE}\install_quark.ps1" install_quark_from_current_src "false"
if (${LASTEXITCODE} -ne 0) { exit 1 }

# Step 5: Verify basic Quark import (no kernel compilation)
& "${HERE}\install_quark.ps1" verify_quark_basic_import
if (${LASTEXITCODE} -ne 0) { exit 1 }

# Step 6: Clean PyTorch extensions cache to ensure fresh compilation
& "${HERE}\install_quark.ps1" clean_quark_torch_extensions_cache
if (${LASTEXITCODE} -ne 0) { exit 1 }

# Step 7: Verify Quark import with kernel compilation (triggers C++ compilation)
& "${HERE}\install_quark.ps1" verify_quark_import_with_kernel_build
if (${LASTEXITCODE} -ne 0) { exit 1 }

# Step 8: Verify compiled kernel binaries exist
if ([string]::IsNullOrEmpty(${ExtensionSubdir})) {
    & "${HERE}\install_quark.ps1" check_kernel_binaries
} else {
    & "${HERE}\install_quark.ps1" check_kernel_binaries ${ExtensionSubdir}
}
if (${LASTEXITCODE} -ne 0) { exit 1 }

# Step 9: Clean up conda environment
& "${HERE}\install_quark.ps1" unset_conda ${CondaDir} ${CondaEnvName}
if (${LASTEXITCODE} -ne 0) { exit 1 }
