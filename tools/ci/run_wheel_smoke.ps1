#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# A pip constraints file pins the active env's torch+torchvision so
# ``pip install -r test/requirements.txt`` can't clobber the matrix-pinned
# ROCm/CUDA wheels (a swapped torch leaves torchvision ABI-mismatched).

[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)] [string]$WheelPath,
    [Parameter(Mandatory=$true)] [string]$TransformersVersion
)

$ErrorActionPreference = "Stop"

# Resolve `python` / `pip` by absolute path to $env:CONDA_PREFIX: on the
# persistent [Windows] runner pool a runner-default env's `Scripts` dir
# precedes $GITHUB_PATH appends, so bare `pip`/`python` resolve to the wrong
# env (mismatched torch/torchvision ABI).
if ([string]::IsNullOrEmpty($env:CONDA_PREFIX)) {
    throw "CONDA_PREFIX is not set. The 'Set up conda env via install_quark.ps1 (Windows)' step must run first."
}
$pythonExe = Join-Path $env:CONDA_PREFIX "python.exe"
$pipExe = Join-Path $env:CONDA_PREFIX "Scripts\pip.exe"
Write-Host "Using python = $pythonExe"
Write-Host "Using pip    = $pipExe"

$constraintsFile = Join-Path $env:RUNNER_TEMP "quark-pip-constraints.txt"
& $pipExe freeze | Select-String -Pattern "^(torch|torchvision)==" | ForEach-Object { $_.Line } | Out-File -Encoding ascii $constraintsFile
Write-Host "Pinning torch + torchvision via pip constraints:"
Get-Content $constraintsFile

# brevitas is installed with --no-deps because its setuptools<70.0 pin conflicts with newer
# torch's setuptools>=77.0.3; its other runtime deps are listed in test/requirements.txt.
# TODO: Remove explicit brevitas install, and add it back to `test/requirements.txt` once
# https://github.com/Xilinx/brevitas/pull/1563 is released.
& $pipExe install --no-deps brevitas
if ($LASTEXITCODE -ne 0) { throw "pip install brevitas failed" }

& $pipExe install -c $constraintsFile -r ./test/requirements.txt
if ($LASTEXITCODE -ne 0) { throw "pip install -r test/requirements.txt failed" }

& $pipExe install -c $constraintsFile "transformers==$TransformersVersion"
if ($LASTEXITCODE -ne 0) { throw "pip install transformers failed" }

Write-Host "Installing built wheel: $WheelPath"
& $pipExe install -c $constraintsFile $WheelPath
if ($LASTEXITCODE -ne 0) { throw "pip install wheel failed" }

& $pythonExe -c "import quark; print(quark.__version__)"
if ($LASTEXITCODE -ne 0) { throw "import quark failed" }

# `-X utf8` avoids a Windows cp1252 UnicodeDecodeError (byte 0x81) when pytest
# collection transitively imports `trl`; no-op on Linux, so the .sh mirror
# omits it.
& $pythonExe -X utf8 -m pytest -m "not require_dual_gpu" `
    --ignore=test/test_for_cli `
    --tb=line --color=no `
    test/test_for_common test/test_for_onnx test/test_for_torch
if ($LASTEXITCODE -ne 0) { throw "pytest failed" }
