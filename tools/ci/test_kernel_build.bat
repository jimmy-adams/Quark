@echo off

set HERE=%~dp0
set conda_dir=%1
set workspace_root_dir=%2
set python_version=%3
set extension_subdir=%4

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

if "%python_version%"=="" (
    echo "ERROR: The INPUT python_version must be set, but is not set."
    exit /b 1
)
set PYTHON_VERSION=%python_version%

if "%extension_subdir%"=="" (
    echo "ERROR: The INPUT extension_subdir must be set, but is not set."
    exit /b 1
)

echo "conda_dir: %conda_dir%"
echo "workspace_root_dir: %workspace_root_dir%"
echo "python_version: %python_version%"
echo "extension_subdir: %extension_subdir%"

call %HERE%\install_quark.bat set_conda %conda_dir% %python_version% quark_reg_py311_onnxruntime1170_torch231 || exit /b 1
call %HERE%\install_quark.bat install_requirements 1.17.0 || exit /b 1
call %HERE%\install_quark.bat install_quark_from_current_src "false" || exit /b 1
call %HERE%\install_quark.bat verify_quark_basic_import || exit /b 1
call %HERE%\install_quark.bat clean_quark_torch_extensions_cache || exit /b 1
call %HERE%\install_quark.bat verify_quark_import_with_kernel_build || exit /b 1
call %HERE%\install_quark.bat check_kernel_binaries %extension_subdir% || exit /b 1
call %HERE%\install_quark.bat unset_conda %conda_dir% quark_reg_py311_onnxruntime1170_torch231 || exit /b 1
