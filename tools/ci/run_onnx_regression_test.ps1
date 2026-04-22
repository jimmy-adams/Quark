# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

param (
    [Parameter(Mandatory = $true)]
    [string]$NOTEBOOK_NAME,

    [Parameter(Mandatory = $true)]
    [string]$NOTEBOOK_PATH,

    [Parameter(Mandatory = $true)]
    [string]$WORKSPACE_ROOT_DIR,

    [Parameter(Mandatory = $false)]
    [string]$MODEL_NAME = "",

    [Parameter(Mandatory = $false)]
    [string]$FREQUENCY = ""
)

# Stop on PowerShell errors.
$ErrorActionPreference = 'Stop'

function Assert-LastExitCode {
    param([string]$CommandName)

    if ($LASTEXITCODE -ne 0) {
        throw "$CommandName failed with exit code $LASTEXITCODE."
    }
}

Write-Host "Regression test args: NOTEBOOK_NAME=$NOTEBOOK_NAME NOTEBOOK_PATH=$NOTEBOOK_PATH WORKSPACE_ROOT_DIR=$WORKSPACE_ROOT_DIR MODEL_NAME=$MODEL_NAME FREQUENCY=$FREQUENCY"

$LOG_DIR = Join-Path $WORKSPACE_ROOT_DIR "logs_regression_test"
New-Item -ItemType Directory -Path $LOG_DIR -Force | Out-Null

# GitHub Actions detection
if ($env:GITHUB_ACTIONS -eq "true") {
    Write-Host "Running on GitHub Actions"

    $MIN_SLEEP = 10
    $MAX_SLEEP = 600
    $RANDOM_SLEEP = Get-Random -Minimum $MIN_SLEEP -Maximum ($MAX_SLEEP + 1)

    Write-Host "Sleeping for $RANDOM_SLEEP seconds..."
    Start-Sleep -Seconds $RANDOM_SLEEP
    Write-Host "Awake!"
} else {
    Write-Host "Not running on GitHub Actions"
}

# Move to notebook directory
$NOTEBOOK_DIR = Join-Path $WORKSPACE_ROOT_DIR "tutorials\onnx\$NOTEBOOK_PATH"
if (-not (Test-Path $NOTEBOOK_DIR)) {
    throw "Notebook directory not found: $NOTEBOOK_DIR"
}
Set-Location $NOTEBOOK_DIR

$effectiveModelName = $MODEL_NAME
$LOG_FILE = Join-Path $LOG_DIR "$NOTEBOOK_NAME.log"
if ($effectiveModelName) {
    $LOG_FILE = Join-Path $LOG_DIR "$effectiveModelName.log"
}

function Log {
    param([string]$Message)
    $Message | Tee-Object -FilePath $LOG_FILE -Append
}

$start = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()

pip install -r requirements.txt
Assert-LastExitCode "pip install -r requirements.txt"

pip install "optimum[exporters,onnxruntime]"
Assert-LastExitCode 'pip install "optimum[exporters,onnxruntime]"'

Log "Running notebook: $NOTEBOOK_NAME.ipynb"
Log "Log is: $LOG_FILE"

$nbconvertArgs = @(
    "nbconvert"
    "--to", "notebook"
    "--debug"
    "--execute"
    "--ExecutePreprocessor.extra_arguments=--workspace_dir=$WORKSPACE_ROOT_DIR"
    "--ExecutePreprocessor.timeout=-1"
    "--ExecutePreprocessor.allow_errors=True"
    "--TagRemovePreprocessor.enabled=False"
)

if ($MODEL_NAME) {
    $nbconvertArgs += "--ExecutePreprocessor.extra_arguments=--model_name=$MODEL_NAME"
}

if ($FREQUENCY) {
    $nbconvertArgs += "--ExecutePreprocessor.extra_arguments=--frequency=$FREQUENCY"
}

$nbconvertArgs += "$NOTEBOOK_NAME.ipynb"

jupyter @nbconvertArgs 2>&1 | Tee-Object -FilePath $LOG_FILE -Append
Assert-LastExitCode "jupyter nbconvert"

$end = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
$elapsed = $end - $start

$elapsedTime = [TimeSpan]::FromSeconds($elapsed)
Write-Host ("Time elapsed: {0:hh\:mm\:ss}" -f $elapsedTime)

Log "Test finished."
