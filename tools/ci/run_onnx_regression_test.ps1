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

# The runner executes as NT AUTHORITY\NETWORK SERVICE, whose profile temp dir
# (C:\WINDOWS\ServiceProfiles\NetworkService\AppData\Local\Temp) is not writable
# by this process. jupyter writes the kernel connection file there by default,
# which fails with "PermissionError: [Errno 13]". Point jupyter's runtime/data/
# config dirs AND TEMP/TMP at a writable, per-runner workspace location so the
# connection file (and any temp file) lands somewhere we can write -- this also
# isolates each concurrent matrix job from the shared service-account temp.
$jupyterDir = Join-Path $WORKSPACE_ROOT_DIR ".jupyter"
$env:JUPYTER_RUNTIME_DIR = Join-Path $jupyterDir "runtime"
$env:JUPYTER_DATA_DIR = Join-Path $jupyterDir "data"
$env:JUPYTER_CONFIG_DIR = Join-Path $jupyterDir "config"
$tempDir = Join-Path $WORKSPACE_ROOT_DIR ".tmp"
$env:TEMP = $tempDir
$env:TMP = $tempDir
New-Item -ItemType Directory -Force -Path `
    $env:JUPYTER_RUNTIME_DIR, $env:JUPYTER_DATA_DIR, $env:JUPYTER_CONFIG_DIR, $tempDir | Out-Null

# jupyter_core's secure_write restricts the connection file's ACL to the file
# owner (win32_restrict_file_to_user) before reopening it. Under the runner's
# NT AUTHORITY\NETWORK SERVICE service account that restricted ACL denies the
# process its own reopen -> "PermissionError: [Errno 13]", no matter how
# writable the directory is. Allow plain (non-ACL-restricted) writes so the
# kernel connection file can be created.
$env:JUPYTER_ALLOW_INSECURE_WRITES = "true"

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

# jupyter (with --debug) writes its normal progress/log lines to stderr. With
# 2>&1 merging stderr into the success stream AND $ErrorActionPreference='Stop',
# PowerShell turns the first such stderr line into a terminating
# NativeCommandError -- failing the step before the notebook even runs. Relax the
# preference for this call only; a genuine failure is still caught below via
# $LASTEXITCODE.
$prevEAP = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
jupyter @nbconvertArgs 2>&1 | Tee-Object -FilePath $LOG_FILE -Append
$ErrorActionPreference = $prevEAP
Assert-LastExitCode "jupyter nbconvert"

$end = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
$elapsed = $end - $start

$elapsedTime = [TimeSpan]::FromSeconds($elapsed)
Write-Host ("Time elapsed: {0:hh\:mm\:ss}" -f $elapsedTime)

Log "Test finished."

# Tee-Object in PowerShell 5.1 writes UTF-16 LE, which breaks downstream
# Python/Sphinx readers that expect UTF-8. Re-encode the log file to UTF-8.
if (Test-Path $LOG_FILE) {
    $content = [System.IO.File]::ReadAllText($LOG_FILE, [System.Text.Encoding]::Unicode)
    [System.IO.File]::WriteAllText($LOG_FILE, $content, (New-Object System.Text.UTF8Encoding $false))
}
