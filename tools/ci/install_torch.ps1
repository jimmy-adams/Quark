#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# install_torch.ps1 - PyTorch installation script for Windows
#
# Installs PyTorch and torchvision for the specified accelerator + torch
# version. Supports CPU, CUDA (11.8, 12.6, 12.8, 12.9, 13.0, 13.2), and ROCm
# (6.4, 7.0, 7.1, 7.2) variants. Uses pip from the activated conda environment.
#
# The torch version list per accelerator mirrors what upstream actually
# publishes on https://download.pytorch.org/whl/<slug>/torch -- keep in
# sync with install_torch.sh.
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

# Canonical torch -> torchvision pin. The two are released in lockstep so
# the mapping is independent of the platform index.
${torchvisionMap} = @{
    "2.0.0"  = "0.15.1"
    "2.0.1"  = "0.15.2"
    "2.1.0"  = "0.16.0"
    "2.1.1"  = "0.16.1"
    "2.1.2"  = "0.16.2"
    "2.2.0"  = "0.17.0"
    "2.2.1"  = "0.17.1"
    "2.2.2"  = "0.17.2"
    "2.3.0"  = "0.18.0"
    "2.3.1"  = "0.18.1"
    "2.4.0"  = "0.19.0"
    "2.4.1"  = "0.19.1"
    "2.5.0"  = "0.20.0"
    "2.5.1"  = "0.20.1"
    "2.6.0"  = "0.21.0"
    "2.7.0"  = "0.22.0"
    "2.7.1"  = "0.22.1"
    "2.8.0"  = "0.23.0"
    "2.9.0"  = "0.24.0"
    "2.9.1"  = "0.24.1"
    "2.10.0" = "0.25.0"
    "2.11.0" = "0.26.0"
    "2.12.0" = "0.27.0"
    "2.12.1" = "0.27.1"
    "2.13.0" = "0.28.0"
}

# Per-accelerator: pip index URL and torch versions actually published there.
${accelMap} = @{
    "cpu" = @{
        index    = "https://download.pytorch.org/whl/cpu"
        versions = @("2.0.0","2.0.1","2.1.0","2.1.1","2.1.2","2.2.0","2.2.1","2.2.2","2.3.0","2.3.1","2.4.0","2.4.1","2.5.0","2.5.1","2.6.0","2.7.0","2.7.1","2.8.0","2.9.0","2.9.1","2.10.0","2.11.0","2.12.0","2.12.1","2.13.0")
    }
    "cuda-11.8" = @{
        index    = "https://download.pytorch.org/whl/cu118"
        versions = @("2.0.0","2.0.1","2.1.0","2.1.1","2.1.2","2.2.0","2.2.1","2.2.2","2.3.0","2.3.1","2.4.0","2.4.1","2.5.0","2.5.1","2.6.0","2.7.0","2.7.1")
    }
    "cuda-12.6" = @{
        index    = "https://download.pytorch.org/whl/cu126"
        versions = @("2.6.0","2.7.0","2.7.1","2.8.0","2.9.0","2.9.1","2.10.0","2.11.0","2.12.0","2.12.1","2.13.0")
    }
    "cuda-12.8" = @{
        index    = "https://download.pytorch.org/whl/cu128"
        versions = @("2.7.0","2.7.1","2.8.0","2.9.0","2.9.1","2.10.0","2.11.0")
    }
    "cuda-12.9" = @{
        index    = "https://download.pytorch.org/whl/cu129"
        versions = @("2.8.0","2.9.0","2.9.1")
    }
    "cuda-13.0" = @{
        index    = "https://download.pytorch.org/whl/cu130"
        versions = @("2.9.0","2.9.1","2.10.0","2.11.0","2.12.0","2.12.1","2.13.0")
    }
    "cuda-13.2" = @{
        index    = "https://download.pytorch.org/whl/cu132"
        versions = @("2.13.0")
    }
    "rocm-6.4" = @{
        index    = "https://download.pytorch.org/whl/rocm6.4"
        versions = @("2.8.0","2.9.0","2.9.1")
    }
    "rocm-7.0" = @{
        index    = "https://download.pytorch.org/whl/rocm7.0"
        versions = @("2.10.0")
    }
    "rocm-7.1" = @{
        index    = "https://download.pytorch.org/whl/rocm7.1"
        versions = @("2.10.0","2.11.0","2.12.0","2.12.1","2.13.0")
    }
    "rocm-7.2" = @{
        index    = "https://download.pytorch.org/whl/rocm7.2"
        versions = @("2.11.0","2.12.0","2.12.1","2.13.0")
    }
}

# Determine accelerator key. ``-match`` strips an optional patch suffix
# (e.g. ``cuda-12.8.1`` -> ``cuda-12.8``) so the table is keyed by
# major.minor only -- mirrors the bash sibling's case-glob behaviour.
${hwKey} = $null
if (${acceleratorVersionLower} -eq "cpu") {
    ${hwKey} = "cpu"
} elseif (${acceleratorVersionLower} -match '^(cuda-\d+\.\d+)(\.\d+)?$') {
    ${hwKey} = $matches[1]
} elseif (${acceleratorVersionLower} -match '^(rocm-\d+\.\d+)(\.\d+)?$') {
    ${hwKey} = $matches[1]
} else {
    Write-Error "Invalid accelerator version: ${AcceleratorVersion}"
    Write-Host "Supported values: cpu, cuda-11.8, cuda-12.6, cuda-12.8, cuda-12.9, cuda-13.0, cuda-13.2, rocm-6.4, rocm-7.0, rocm-7.1, rocm-7.2"
    exit 1
}

if (-not ${accelMap}.ContainsKey(${hwKey})) {
    Write-Error "Unsupported accelerator version: ${AcceleratorVersion}"
    exit 1
}

# Normalise major.minor torch shorthands (e.g. "2.10") to "2.10.0".
${resolvedTorch} = ${TorchVersion}
if (${resolvedTorch} -match '^\d+\.\d+$') {
    ${resolvedTorch} = "${resolvedTorch}.0"
}

if (-not ${accelMap}[${hwKey}].versions.Contains(${resolvedTorch})) {
    Write-Error "Invalid pytorch version ${TorchVersion} for ${AcceleratorVersion}"
    Write-Host ("Supported torch versions on {0}: {1}" -f ${hwKey}, (${accelMap}[${hwKey}].versions -join ", "))
    exit 1
}

if (-not ${torchvisionMap}.ContainsKey(${resolvedTorch})) {
    Write-Error "No torchvision pin known for torch ${resolvedTorch}"
    exit 1
}

${torchvisionVersion} = ${torchvisionMap}[${resolvedTorch}]
${indexUrl} = ${accelMap}[${hwKey}].index

Write-Host ("Installing PyTorch for {0} (torch={1}, torchvision={2}, index={3})" -f ${AcceleratorVersion}, ${resolvedTorch}, ${torchvisionVersion}, ${indexUrl})

# Get pip path from conda environment (MUST use conda env pip, no fallback)
if (-not ${env:CONDA_PREFIX}) {
    Write-Error "CONDA_PREFIX is not set. Conda environment must be activated."
    exit 1
}
${pipCmd} = "${env:CONDA_PREFIX}\Scripts\pip.exe"

& "${pipCmd}" install "torch==${resolvedTorch}" "torchvision==${torchvisionVersion}" --index-url "${indexUrl}"
if (${LASTEXITCODE} -ne 0) {
    Write-Error "Failed to install PyTorch ${TorchVersion} for ${AcceleratorVersion}"
    exit 1
}

Write-Host "Successfully installed PyTorch ${TorchVersion} for ${AcceleratorVersion}"
