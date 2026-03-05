#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# install_onnxruntime.ps1 - ONNX Runtime installation script for Windows
#
# This script installs ONNX Runtime for the specified accelerator version and version.
# Supports CPU, CUDA (11.x, 12.x), and ROCm variants. For CPU and CUDA 12.x,
# attempts to install from PyPI first, falling back to Artifactory if needed.
# For CUDA 11.x and ROCm, installs from custom indices or Artifactory.
#
# Usage:
#   .\install_onnxruntime.ps1 install_onnxruntime <version> <accelerator_version> `
#     <python_version> <conda_env_name> <workspace_root_dir>
#

param(
    [Parameter(Mandatory=$true, Position=0)]
    [string]$FunctionName,

    [Parameter(ValueFromRemainingArguments=$true)]
    [string[]]$Arguments
)

${ErrorActionPreference} = "Stop"

<#
.SYNOPSIS
    Installs ONNX Runtime from Xilinx Artifactory.

.DESCRIPTION
    Queries Xilinx Artifactory for the specified ONNX Runtime wheel, downloads it,
    and installs it using pip from the activated conda environment.

.PARAMETER OnnxRuntimeVersion
    ONNX Runtime version to install (e.g., "1.22.0").

.PARAMETER AcceleratorVersion
    Accelerator version (e.g., "cpu", "cuda-12.8", "rocm-6.4").

.PARAMETER OnnxRuntimeFlavor
    ONNX Runtime package name (e.g., "onnxruntime", "onnxruntime_rocm").

.PARAMETER PythonVersion
    Python version (e.g., "3.13") used to match wheel compatibility.
#>
function Install-OnnxRuntimeFromArtifactory {
    param(
        [string]$OnnxRuntimeVersion,
        [string]$AcceleratorVersion,
        [string]$OnnxRuntimeFlavor,
        [string]$PythonVersion
    )

    Write-Host "Calling Install-OnnxRuntimeFromArtifactory ${OnnxRuntimeVersion} ${AcceleratorVersion} ${OnnxRuntimeFlavor} ${PythonVersion}"

    # Construct Artifactory API URL for querying available wheels
    ${baseUrl} = "https://xcoartifactory.xilinx.com/artifactory"
    ${searchUrl} = "/api/storage"
    ${basePartUrl} = "/uai-pip-local/onnxruntime/${AcceleratorVersion}"

    # Convert Python version format (3.13 -> 313) for wheel filename matching
    ${pythonVersionNoDots} = ${PythonVersion} -replace '\.', ''

    # Query Artifactory API for matching wheel file
    ${apiUrl} = "${baseUrl}${searchUrl}${basePartUrl}" + "?lastModified"
    Write-Host "Querying Artifactory: ${apiUrl}"

    try {
        ${response} = Invoke-RestMethod -Uri ${apiUrl} -UseBasicParsing -SkipCertificateCheck
        ${whlname} = (${response}.children | Where-Object {
            ${_}.uri -match "${OnnxRuntimeFlavor}-${OnnxRuntimeVersion}-cp${pythonVersionNoDots}.*\.whl$"
        } | Select-Object -First 1).uri

        if (-not ${whlname}) {
            Write-Error "Could not find ONNXRuntime wheel for version ${OnnxRuntimeVersion}"
            exit 1
        }

        ${whlname} = ${whlname}.TrimStart('/')
        Write-Host "Found wheel: ${whlname}"
    } catch {
        Write-Error "Failed to query Artifactory for ONNXRuntime wheel version ${OnnxRuntimeVersion}"
        Write-Error ${_}.Exception.Message
        exit 1
    }

    # Download wheel
    ${whlWithUrl} = "${baseUrl}${basePartUrl}/${whlname}"
    Write-Host "Downloading ONNXRuntime wheel from ${whlWithUrl}..."

    try {
        Invoke-WebRequest -Uri ${whlWithUrl} -OutFile ${whlname} -UseBasicParsing -SkipCertificateCheck
    } catch {
        Write-Error "Failed to download ONNXRuntime wheel"
        Write-Error ${_}.Exception.Message
        exit 1
    }

    # Get pip path from conda environment (MUST use conda env pip, no fallback)
    if (-not ${env:CONDA_PREFIX}) {
        Write-Error "CONDA_PREFIX is not set. Conda environment must be activated."
        exit 1
    }
    ${pipCmd} = "${env:CONDA_PREFIX}\Scripts\pip.exe"

    # Install wheel
    if (${whlname} -match '\.whl$') {
        Write-Host "Installing ONNXRuntime wheel ${whlname}..."
        & "${pipCmd}" install --trusted-host xcoartifactory.xilinx.com ${whlname}
        if (${LASTEXITCODE} -ne 0) {
            Write-Error "Failed to install ONNXRuntime wheel"
            Remove-Item ${whlname} -ErrorAction SilentlyContinue
            exit 1
        }
        Remove-Item ${whlname} -ErrorAction SilentlyContinue
    } else {
        Write-Error "Downloaded file is not a wheel file"
        Remove-Item ${whlname} -ErrorAction SilentlyContinue
        exit 1
    }
}

<#
.SYNOPSIS
    Installs ONNX Runtime for the specified accelerator version and version.

.DESCRIPTION
    Installs ONNX Runtime from PyPI (preferred) or Artifactory based on accelerator version:
    - CPU: PyPI first, fallback to Artifactory
    - CUDA 11.x: Custom Visual Studio index
    - CUDA 12.x: PyPI
    - ROCm: Artifactory
    Requires conda environment to be activated (handled by calling script).
    Verifies exact version is installed (no fallback to different versions).

.PARAMETER OnnxRuntimeVersion
    ONNX Runtime version to install (e.g., "1.22.0").

.PARAMETER AcceleratorVersion
    Accelerator version (e.g., "cpu", "cuda-12.8", "rocm-6.4").

.PARAMETER PythonVersion
    Python version (e.g., "3.13").

.PARAMETER CondaEnvName
    Conda environment name (for reference, not used directly).

.PARAMETER WorkspaceRootDir
    Workspace root directory (sets HOME if provided).
#>
function Install-OnnxRuntime {
    param(
        [string]$OnnxRuntimeVersion,
        [string]$AcceleratorVersion,
        [string]$PythonVersion,
        [string]$CondaEnvName,
        [string]$WorkspaceRootDir
    )

    Write-Host "Calling Install-OnnxRuntime ${OnnxRuntimeVersion} ${AcceleratorVersion} ${PythonVersion} ${CondaEnvName} ${WorkspaceRootDir}"

    if ([string]::IsNullOrEmpty(${OnnxRuntimeVersion})) {
        Write-Host "WARNING: onnxruntime_version is not provided. Skipping ONNXRuntime installation."
        return
    }

    Write-Host "Installing ONNX Runtime ${OnnxRuntimeVersion}..."

    if (-not [string]::IsNullOrEmpty(${WorkspaceRootDir})) {
        ${env:HOME} = ${WorkspaceRootDir}
    }

    if (-not ${env:CONDA_PREFIX}) {
        Write-Error "CONDA_PREFIX is not set. Conda environment must be activated."
        exit 1
    }
    ${pipCmd} = "${env:CONDA_PREFIX}\Scripts\pip.exe"

    ${acceleratorVersionLower} = ${AcceleratorVersion}.ToLower()
    if (${acceleratorVersionLower} -eq "cpu") {
        # Check if exact version is available on PyPI (preferred source)
        ${versionsOutput} = & "${pipCmd}" index versions onnxruntime 2>&1 | Out-String
        if (${versionsOutput} -match ${OnnxRuntimeVersion}) {
            Write-Host "Installing ONNXRuntime ${OnnxRuntimeVersion} for CPU from (official) pypi.org"
            & "${pipCmd}" install --no-cache-dir "onnxruntime==${OnnxRuntimeVersion}"
            if (${LASTEXITCODE} -ne 0) {
                Write-Error "Failed to install ONNXRuntime ${OnnxRuntimeVersion} from PyPI"
                exit 1
            }
        } else {
            Write-Host "Installing ONNXRuntime ${OnnxRuntimeVersion} for CPU from xcoartifactory.xilinx.com"
            Install-OnnxRuntimeFromArtifactory -OnnxRuntimeVersion ${OnnxRuntimeVersion} -AcceleratorVersion "cpu" -OnnxRuntimeFlavor "onnxruntime" -PythonVersion ${PythonVersion}
            if (${LASTEXITCODE} -ne 0) {
                Write-Error "Failed to install ONNXRuntime ${OnnxRuntimeVersion} from Artifactory"
                exit 1
            }
        }
    } elseif (${acceleratorVersionLower} -match '^cuda-11') {
        Write-Host "Installing ONNXRuntime ${OnnxRuntimeVersion} for CUDA 11.x"
        # Check if exact version is available from CUDA 11.x custom index
        ${indexUrl} = "https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-11/pypi/simple/"
        ${versionsOutput} = & "${pipCmd}" index versions onnxruntime-gpu --extra-index-url ${indexUrl} 2>&1 | Out-String
        if (${versionsOutput} -match ${OnnxRuntimeVersion}) {
            & "${pipCmd}" install --no-cache-dir "onnxruntime-gpu==${OnnxRuntimeVersion}" --extra-index-url ${indexUrl}
            if (${LASTEXITCODE} -ne 0) {
                Write-Error "Failed to install ONNXRuntime ${OnnxRuntimeVersion} for CUDA 11.x"
                exit 1
            }
        } else {
            Write-Error "ONNXRuntime version ${OnnxRuntimeVersion} not found for CUDA 11.x. Available versions: ${versionsOutput}"
            exit 1
        }
    } elseif (${acceleratorVersionLower} -match '^cuda-12') {
        Write-Host "Installing ONNXRuntime ${OnnxRuntimeVersion} for CUDA 12.x"
        # Check if exact version is available on PyPI
        ${versionsOutput} = & "${pipCmd}" index versions onnxruntime-gpu 2>&1 | Out-String
        if (${versionsOutput} -match ${OnnxRuntimeVersion}) {
            & "${pipCmd}" install --no-cache-dir "onnxruntime-gpu==${OnnxRuntimeVersion}"
            if (${LASTEXITCODE} -ne 0) {
                Write-Error "Failed to install ONNXRuntime ${OnnxRuntimeVersion} for CUDA 12.x"
                exit 1
            }
        } else {
            Write-Error "ONNXRuntime version ${OnnxRuntimeVersion} not found for CUDA 12.x on PyPI. Available versions: ${versionsOutput}"
            exit 1
        }
    } elseif (${acceleratorVersionLower} -match '^rocm') {
        # Extract ROCm version (e.g., rocm-7.1 -> 7.1)
        ${rocmVersion} = ${acceleratorVersionLower} -replace '^rocm-', ''
        ${rocmMajor} = [int](${rocmVersion}.Split('.')[0])

        # For ROCm 7.x and above, use CPU ONNXRuntime due to build compatibility issues
        if (${rocmMajor} -ge 7) {
            Write-Host "Installing ONNXRuntime ${OnnxRuntimeVersion} for ROCm ${rocmVersion} (using CPU variant due to ROCm 7.x build incompatibilities)"

            # Check if exact version is available on PyPI (preferred source)
            ${versionsOutput} = & "${pipCmd}" index versions onnxruntime 2>&1 | Out-String
            if (${versionsOutput} -match ${OnnxRuntimeVersion}) {
                Write-Host "Installing ONNXRuntime ${OnnxRuntimeVersion} for CPU from (official) pypi.org"
                & "${pipCmd}" install --no-cache-dir "onnxruntime==${OnnxRuntimeVersion}"
                if (${LASTEXITCODE} -ne 0) {
                    Write-Error "Failed to install ONNXRuntime ${OnnxRuntimeVersion} from PyPI"
                    exit 1
                }
            } else {
                Write-Host "Installing ONNXRuntime ${OnnxRuntimeVersion} for CPU from xcoartifactory.xilinx.com"
                Install-OnnxRuntimeFromArtifactory -OnnxRuntimeVersion ${OnnxRuntimeVersion} -AcceleratorVersion "cpu" -OnnxRuntimeFlavor "onnxruntime" -PythonVersion ${PythonVersion}
                if (${LASTEXITCODE} -ne 0) {
                    Write-Error "Failed to install ONNXRuntime ${OnnxRuntimeVersion} from Artifactory"
                    exit 1
                }
            }
        } else {
            # ROCm 6.x and below: use ROCm-specific variant
            Write-Host "Installing ONNXRuntime ${OnnxRuntimeVersion} for ROCM ${rocmVersion}"
            Install-OnnxRuntimeFromArtifactory -OnnxRuntimeVersion ${OnnxRuntimeVersion} -AcceleratorVersion ${AcceleratorVersion} -OnnxRuntimeFlavor "onnxruntime_rocm" -PythonVersion ${PythonVersion}
            if (${LASTEXITCODE} -ne 0) {
                Write-Error "Failed to install ONNXRuntime ${OnnxRuntimeVersion} for ROCM"
                exit 1
            }
        }
    } else {
        Write-Error "Invalid accelerator version ${AcceleratorVersion}"
        exit 1
    }

    Write-Host "ONNXRuntime installation completed successfully"
}

# Main execution
try {
    switch (${FunctionName}.ToLower()) {
        "_install_onnxruntime_from_artifactory" {
            Install-OnnxRuntimeFromArtifactory -OnnxRuntimeVersion ${Arguments}[0] -AcceleratorVersion ${Arguments}[1] -OnnxRuntimeFlavor ${Arguments}[2] -PythonVersion ${Arguments}[3]
        }
        "install_onnxruntime" {
            Install-OnnxRuntime -OnnxRuntimeVersion ${Arguments}[0] -AcceleratorVersion ${Arguments}[1] -PythonVersion ${Arguments}[2] -CondaEnvName ${Arguments}[3] -WorkspaceRootDir ${Arguments}[4]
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
