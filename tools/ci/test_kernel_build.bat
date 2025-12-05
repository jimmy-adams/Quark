@echo off

@REM
@REM Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
@REM SPDX-License-Identifier: MIT
@REM

set HERE=%~dp0
set conda_dir=%1
set workspace_root_dir=%2
set conda_env_name=%3
set python_version=%4
set onnxruntime_version=%5
set torch_version=%6
set extension_subdir=%7
set transformers_version=%8

if "%conda_dir%"=="" (
    echo "ERROR: The INPUT conda_dir must be set, but is not set."
    exit /b 1
)

@REM rem Make sure conda is on the PATH
@REM set PATH=%conda_dir%\Scripts;%conda_dir%\condabin;%PATH%

if "%workspace_root_dir%"=="" (
    echo "ERROR: The INPUT workspace_root_dir must be set, but is not set."
    exit /b 1
)
set WORKSPACE_ROOT_DIR=%workspace_root_dir%

if "%conda_env_name%"=="" (
    echo "ERROR: The INPUT conda_env_name must be set, but is not set."
    exit /b 1
)

if "%python_version%"=="" (
    echo "ERROR: The INPUT python_version must be set, but is not set."
    exit /b 1
)
set PYTHON_VERSION=%python_version%

if "%onnxruntime_version%"=="" (
    echo "ERROR: The INPUT onnxruntime_version must be set, but is not set."
    exit /b 1
)

if "%torch_version%"=="" (
    echo "ERROR: The INPUT torch_version must be set, but is not set."
    exit /b 1
)

if "%extension_subdir%"=="" (
    echo "ERROR: The INPUT extension_subdir must be set, but is not set."
    exit /b 1
)

if "%transformers_version%"=="" (
    echo "ERROR: The INPUT transformers_version must be set, but is not set."
    exit /b 1
)

echo "conda_dir: %conda_dir%"
echo "workspace_root_dir: %workspace_root_dir%"
echo "conda_env_name: %conda_env_name%"
echo "python_version: %python_version%"
echo "onnxruntime_version: %onnxruntime_version%"
echo "torch_version: %torch_version%"
echo "transformers_version: %transformers_version%"
echo "extension_subdir: %extension_subdir%"

call %HERE%\install_quark.bat set_conda %conda_dir% %python_version% %conda_env_name% %onnxruntime_version% %torch_version% %transformers_version% || exit /b 1

rem Activate conda environment in parent script so it persists for all subsequent calls
rem This ensures PATH changes from conda activation are not lost
call "%conda_dir%\Scripts\activate.bat" %conda_env_name%
if %errorlevel% neq 0 (
    echo "ERROR: Failed to activate conda environment %conda_env_name%"
    exit /b 1
)

call %HERE%\install_quark.bat install_quark_from_current_src "false" || exit /b 1
call %HERE%\install_quark.bat verify_quark_basic_import || exit /b 1
call %HERE%\install_quark.bat clean_quark_torch_extensions_cache || exit /b 1
call %HERE%\install_quark.bat verify_quark_import_with_kernel_build || exit /b 1
call %HERE%\install_quark.bat check_kernel_binaries %extension_subdir% || exit /b 1
call %HERE%\install_quark.bat unset_conda %conda_dir% %conda_env_name% || exit /b 1
