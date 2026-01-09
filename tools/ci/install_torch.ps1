#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# install_torch.ps1 - PyTorch installation script for Windows
#
# This script installs PyTorch and torchvision for the specified accelerator version
# and version. Supports CPU, CUDA (11.8, 12.1, 12.4, 12.6, 12.8, 13.0), and
# ROCm (6.1, 6.2, 6.3, 6.4) variants. Uses pip from the activated conda environment.
#
# Usage:
#   .\install_torch.ps1 -TorchVersion <version> -AcceleratorVersion <type> `
#     [-CondaEnvName <name>] [-WorkspaceRootDir <path>]
#

param(
    [Parameter(Mandatory=$true)]
    [string]$TorchVersion,

    [Parameter(Mandatory=$true)]
    [string]$AcceleratorVersion,

    [Parameter(Mandatory=$false)]
    [string]$CondaEnvName = "",

    [Parameter(Mandatory=$false)]
    [string]$WorkspaceRootDir = ""
)

${ErrorActionPreference} = "Stop"

if ([string]::IsNullOrEmpty(${TorchVersion})) {
    Write-Error "torch_version must be set"
    exit 1
}

if ([string]::IsNullOrEmpty(${AcceleratorVersion})) {
    Write-Error "accelerator_version must be set"
    exit 1
}

Write-Host "Installing PyTorch ${TorchVersion} for ${AcceleratorVersion}..."

${acceleratorVersionLower} = ${AcceleratorVersion}.ToLower()

# Define PyTorch installation configurations for each accelerator version and version
# Each entry specifies: torch version constraint, torchvision version, and pip index URL
${torchConfigs} = @{
    "cpu" = @{
        "2.6.0" = @{ torch = "torch~=2.6.0"; torchvision = "torchvision==0.21.0"; index = "https://download.pytorch.org/whl/cpu" }
        "2.7.1" = @{ torch = "torch~=2.7.1"; torchvision = "torchvision==0.22.1"; index = "https://download.pytorch.org/whl/cpu" }
        "2.8.0" = @{ torch = "torch~=2.8.0"; torchvision = "torchvision==0.23.0"; index = "https://download.pytorch.org/whl/cpu" }
        "2.9.0" = @{ torch = "torch~=2.9.0"; torchvision = "torchvision==0.24.0"; index = "https://download.pytorch.org/whl/cpu" }
    }
    "cuda-11.8" = @{
        "2.6.0" = @{ torch = "torch~=2.6.0"; torchvision = "torchvision==0.21.0"; index = "https://download.pytorch.org/whl/cu118" }
        "2.7.1" = @{ torch = "torch~=2.7.1"; torchvision = "torchvision==0.22.1"; index = "https://download.pytorch.org/whl/cu118" }
    }
    "cuda-12.1" = @{
        "2.6.0" = @{ torch = "torch~=2.6.0"; torchvision = "torchvision==0.21.0"; index = "https://download.pytorch.org/whl/cu121" }
    }
    "cuda-12.4" = @{
        "2.6.0" = @{ torch = "torch~=2.6.0"; torchvision = "torchvision==0.21.0"; index = "https://download.pytorch.org/whl/cu124" }
    }
    "cuda-12.6" = @{
        "2.7.1" = @{ torch = "torch==2.7.1"; torchvision = "torchvision==0.22.1"; index = "https://download.pytorch.org/whl/cu126" }
        "2.8.0" = @{ torch = "torch==2.8.0"; torchvision = "torchvision==0.23.0"; index = "https://download.pytorch.org/whl/cu126" }
        "2.9.0" = @{ torch = "torch==2.9.0"; torchvision = "torchvision==0.24.0"; index = "https://download.pytorch.org/whl/cu126" }
    }
    "cuda-12.8" = @{
        "2.7.1" = @{ torch = "torch==2.7.1"; torchvision = "torchvision==0.22.1"; index = "https://download.pytorch.org/whl/cu128" }
        "2.8.0" = @{ torch = "torch==2.8.0"; torchvision = "torchvision==0.23.0"; index = "https://download.pytorch.org/whl/cu128" }
        "2.9.0" = @{ torch = "torch==2.9.0"; torchvision = "torchvision==0.24.0"; index = "https://download.pytorch.org/whl/cu128" }
    }
    "cuda-13.0" = @{
        "2.9.0" = @{ torch = "torch==2.9.0"; torchvision = "torchvision==0.24.0"; index = "https://download.pytorch.org/whl/cu130" }
    }
    "rocm-6.1" = @{
        "2.6.0" = @{ torch = "torch~=2.6.0"; torchvision = "torchvision==0.21.0"; index = "https://download.pytorch.org/whl/rocm6.1" }
    }
    "rocm-6.2" = @{
        "2.6.0" = @{ torch = "torch~=2.6.0"; torchvision = "torchvision==0.21.0"; index = "https://download.pytorch.org/whl/rocm6.2.4" }
        "2.7.1" = @{ torch = "torch==2.7.1"; torchvision = "torchvision==0.22.1"; index = "https://download.pytorch.org/whl/rocm6.2.4" }
    }
    "rocm-6.3" = @{
        "2.6.0" = @{ torch = "torch~=2.6.0"; torchvision = "torchvision==0.21.0"; index = "https://download.pytorch.org/whl/rocm6.2.4" }
        "2.7.1" = @{ torch = "torch==2.7.1"; torchvision = "torchvision==0.22.1"; index = "https://download.pytorch.org/whl/rocm6.3" }
    }
    "rocm-6.4" = @{
        "2.8.0" = @{ torch = "torch~=2.8.0"; torchvision = "torchvision==0.23.0"; index = "https://download.pytorch.org/whl/rocm6.4" }
        "2.9.0" = @{ torch = "torch~=2.9.0"; torchvision = "torchvision==0.24.0"; index = "https://download.pytorch.org/whl/rocm6.4" }
    }
}

# Determine accelerator version key for lookup in configuration table
${hwKey} = $null
if (${acceleratorVersionLower} -eq "cpu") {
    ${hwKey} = "cpu"
} elseif (${acceleratorVersionLower} -match '^cuda-') {
    # Extract CUDA version (e.g., cuda-12.8 -> cuda-12.8)
    ${hwKey} = ${acceleratorVersionLower}
} elseif (${acceleratorVersionLower} -match '^rocm-') {
    # Extract ROCm version (e.g., rocm-6.4 -> rocm-6.4)
    ${hwKey} = ${acceleratorVersionLower}
} else {
    Write-Error "Invalid accelerator version: ${AcceleratorVersion}"
    Write-Host "Supported values: cpu, cuda-11.8, cuda-12.1, cuda-12.4, cuda-12.6, cuda-12.8, cuda-13.0, rocm-6.1, rocm-6.2, rocm-6.3, rocm-6.4"
    exit 1
}

# Look up configuration for this accelerator version and PyTorch version
if (-not ${torchConfigs}.ContainsKey(${hwKey})) {
    Write-Error "Unsupported accelerator version: ${AcceleratorVersion}"
    exit 1
}

if (-not ${torchConfigs}[${hwKey}].ContainsKey(${TorchVersion})) {
    Write-Error "Invalid pytorch version ${TorchVersion} for ${AcceleratorVersion}"
    exit 1
}

${config} = ${torchConfigs}[${hwKey}][${TorchVersion}]
Write-Host "Installing PyTorch for ${AcceleratorVersion}"

# Get pip path from conda environment (MUST use conda env pip, no fallback)
if (-not ${env:CONDA_PREFIX}) {
    Write-Error "CONDA_PREFIX is not set. Conda environment must be activated."
    exit 1
}
${pipCmd} = "${env:CONDA_PREFIX}\Scripts\pip.exe"

& "${pipCmd}" install "$(${config}.torch)" "$(${config}.torchvision)" --index-url ${config}.index
if (${LASTEXITCODE} -ne 0) {
    Write-Error "Failed to install PyTorch ${TorchVersion} for ${AcceleratorVersion}"
    exit 1
}

Write-Host "Successfully installed PyTorch ${TorchVersion} for ${AcceleratorVersion}"
