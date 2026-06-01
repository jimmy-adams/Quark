#
# Copyright (C) 2025 - 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# The Sphinx docs/zip pipeline is hard-skipped on Windows because
# docs/build_docs_with_conda.sh is bash-only. MSVC is pinned to VS 2022 via
# vcvars64 so torch's CUDAExtension uses an MSVC <= 14.4x toolchain (CUDA 12.x's
# host_config.h rejects 14.50+).

[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)] [string]$WorkspaceRootDir,
    [Parameter(Mandatory=$true)] [string]$PackageDir,
    [string]$SkipDocBuild = "0",
    [string]$BuildUniversal = "0"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $PackageDir)) {
    New-Item -ItemType Directory -Path $PackageDir -Force | Out-Null
}
$PackageDirAbs = (Resolve-Path $PackageDir).Path

function Test-Truthy {
    param([string]$Value)
    if ([string]::IsNullOrEmpty($Value)) { return $false }
    return ($Value.ToLower() -in @("1", "true", "yes"))
}

# Resolve python through $env:CONDA_PREFIX, never bare ``python``: on the
# shared-host [Windows] runners a stale ``Miniforge33`` base on PATH has the
# build tooling but no torch, so a bare ``python -m build --no-isolation`` fails
# its torch>=2.2 dependency check. No fallback -- fail loudly.
if (-not $env:CONDA_PREFIX) {
    Write-Error "CONDA_PREFIX is not set; the conda env must be activated (Set-Conda) before packaging. Refusing to fall back to PATH 'python'."
    exit 1
}
$pythonExe = Join-Path $env:CONDA_PREFIX "python.exe"
if (-not (Test-Path $pythonExe)) { Write-Error "python.exe not found at $pythonExe"; exit 1 }

# CUDA 12.x's host_config.h allow-lists MSVC <= 14.4x, but the runner pool
# co-installs VS 2026 (14.50+) which distutils would pick and fail with C1189.
# vswhere pins VS 2022; DISTUTILS_USE_SDK=1 tells distutils the VC env is
# preconfigured so torch's cpp_extension._check_abi doesn't re-probe.
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) { throw "vswhere.exe not found at $vswhere" }
$vsRoot = & $vswhere -version "[17.0,18.0)" -latest -products * -property installationPath
if (-not $vsRoot) { throw "No VS 2022 install found via vswhere -version [17.0,18.0)" }
$vcvars = "$vsRoot\VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $vcvars)) { throw "vcvars64.bat not found at $vcvars" }
Write-Host "Pinning MSVC to VS 2022 via $vcvars (for nvcc compatibility)"

Write-Host "Building Quark wheel package and saving into $PackageDirAbs (cwd $(Get-Location))..."

& $pythonExe -m pip install build setuptools wheel "protobuf-protoc-bin==31.1" mypy-protobuf
if ($LASTEXITCODE -ne 0) { Write-Error "pip install of build deps failed"; exit 1 }

$quarkRelease = Test-Truthy $env:QUARK_RELEASE
$quarkNightly = Test-Truthy $env:QUARK_NIGHTLY

if ($quarkRelease) {
    Write-Host "Building release wheel..."
} elseif ($quarkNightly) {
    Write-Host "Building nightly wheel..."
} else {
    Write-Host "Building regular wheel..."
}

if (Test-Truthy $BuildUniversal) {
    # Build in a throwaway venv where torch isn't importable so setup.py emits a
    # bare py3-none-any wheel (no torch local-version tag, no _C).
    # --skip-dependency-check bypasses the torch>=2.2 build require, unmet here;
    # protoc / protoc-gen-mypy still resolve from the conda env on PATH.
    Write-Host "Universal wheel requested: building a bare py3-none-any wheel in a torch-less venv..."
    $universalVenv = Join-Path ([System.IO.Path]::GetTempPath()) "uvenv_$([System.Guid]::NewGuid().ToString('N'))"
    & $pythonExe -m venv $universalVenv
    if ($LASTEXITCODE -ne 0) { Write-Error "universal venv creation failed"; exit 1 }
    $venvPython = Join-Path $universalVenv "Scripts\python.exe"
    & $venvPython -m pip install --upgrade pip build setuptools wheel
    if ($LASTEXITCODE -ne 0) { Write-Error "universal venv build-dep install failed"; exit 1 }
    & $venvPython -m build --no-isolation --skip-dependency-check "$WorkspaceRootDir" --sdist --wheel --outdir "$PackageDirAbs"
    if ($LASTEXITCODE -ne 0) { Write-Error "python -m build (universal) failed with exit code $LASTEXITCODE"; exit 1 }
} else {
    # Run build through cmd + vcvars so MSVC is on PATH for torch's CUDAExtension;
    # ``cd /d`` re-anchors CWD because vcvars64.bat changes it. Inherit QUARK_* from
    # the PowerShell env block -- do NOT set them via cmd's ``set VAR=value && ...``,
    # which leaks a trailing space that setup.py::string_to_bool rejects.
    $env:DISTUTILS_USE_SDK = "1"
    $buildCmd = "cd /d `"$WorkspaceRootDir`" && `"$pythonExe`" -m build --no-isolation . --sdist --wheel --outdir `"$PackageDirAbs`""
    & cmd /c "`"$vcvars`" && $buildCmd"
    if ($LASTEXITCODE -ne 0) { Write-Error "python -m build failed with exit code $LASTEXITCODE"; exit 1 }
}

$wheels = Get-ChildItem -Path "$PackageDirAbs\*.whl" -ErrorAction SilentlyContinue
if (-not $wheels) {
    Write-Error "ERROR: no wheel produced under $PackageDirAbs"
    exit 1
}
Write-Host "Produced wheel(s):"
$wheels | ForEach-Object { Write-Host "  $($_.FullName)" }

if ($SkipDocBuild -eq "1") {
    Write-Host "Skipping documentation build during Quark packaging. Only a wheel file will be generated!"
} else {
    Write-Host "Skipping documentation build on Windows: docs/build_docs_with_conda.sh is bash-only. Wheel-only artifact produced."
}
