rem This script defines a set of functions that can be called from other scripts
rem The first argument is the function name to call
rem The rest of the arguments are passed to the function
rem The function name is case-insensitive
rem The function name must be defined in the script
rem This script cannot be called directly because it requires a function name as the first argument

@REM
@REM Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
@REM SPDX-License-Identifier: MIT
@REM

@echo off

rem Visual Studio configuration - update these variables to change Visual Studio version
rem Note: Visual Studio 2022 version is "2022"
rem Note: Visual Studio 2026 version is "18"
set VS_VERSION=18
set VS_EDITION=Community
set VS_VCVARS_PATH=C:\Program Files\Microsoft Visual Studio\%VS_VERSION%\%VS_EDITION%\VC\Auxiliary\Build\vcvarsx86_amd64.bat

call:%~1 %*
set exit_code=%errorlevel%
exit /b %exit_code%

:set_conda
    rem Function that creates and activate conda a conda environment with the specified python version
    rem When onnxruntime_version is not provided, onnxruntime is not installed

    rem `shift` must be called to remove the first argument (function name within this script) from %*
    shift
    echo "Calling %*"

    set conda_dir=%~1
    set python_version=%~2
    set conda_env_name=%~3
    set onnxruntime_version=%~4
    set torch_version=%~5
    set transformers_version=%~6

    echo "conda_dir: %conda_dir%"
    echo "conda_env_name: %conda_env_name%"
    echo "python_version: %python_version%"
    echo "onnxruntime_version: %onnxruntime_version%"
    echo "torch_version: %torch_version%"
    echo "transformers_version: %transformers_version%"

    set conda_bin="%conda_dir%\condabin\conda.bat"
    echo "Creating conda environment %conda_env_name% with Python %python_version%..."
    call %conda_bin% create --override-channels -c conda-forge -y -n %conda_env_name% python=%python_version%
    if %errorlevel% neq 0 (
        echo "ERROR: Failed to create conda environment %conda_env_name%"
        exit /b 1
    )

    echo "Activating conda environment %conda_env_name%..."
    call "%conda_dir%\Scripts\activate.bat" %conda_env_name%
    if %errorlevel% neq 0 (
        echo "ERROR: Failed to activate conda environment %conda_env_name%"
        exit /b 1
    )

    echo "Verifying conda environment activation..."
    python --version
    pip --version
    if %errorlevel% neq 0 (
        echo "ERROR: pip is not available after conda activation"
        exit /b 1
    )

    echo "Installing requirements"
    call :install_requirements %onnxruntime_version% %torch_version% %transformers_version%
    if %errorlevel% neq 0 (
        echo "ERROR: Failed to install requirements"
        exit /b 1
    )
    goto :eof

:unset_conda
    rem Function that deactivates and removes the conda environment

    rem `shift` must be called to remove the first argument (function name within this script) from %*
    shift
    echo "Calling %*"
    set conda_dir=%~1
    set conda_env_name=%~2

    set conda_bin="%conda_dir%\condabin\conda.bat"

    call %conda_bin% env list | findstr /B /C:"%conda_env_name%" > nul 2>&1
    if %errorlevel% == 0 (
        echo "Conda environment %conda_env_name%" exists."

        echo "Deactivating conda environment %conda_env_name%..."
        call %conda_bin% deactivate

        echo "Removing conda environment %conda_env_name%..."
        call %conda_bin% env remove -y -n %conda_env_name%
        if %errorlevel% neq 0 (
            echo "ERROR: Failed to remove conda environment %conda_env_name%"
            exit /b 1
        )
    ) else (
        echo "Conda environment %conda_env_name% does not exist. Skipping deactivation and removal."
        exit /b 0
    )
    goto :eof

:install_requirements
    rem Function to install the requirements for the project. Takes 3 arguments: onnxruntime_version, torch_version, and transformers_version
    rem When onnxruntime_version is not provided, onnxruntime is not installed

    rem `shift` is not called because this function is called from other functions
    echo "Calling %*"

    set onnxruntime_version=%~1
    set torch_version=%~2
    set transformers_version=%~3

    pip install torch==%torch_version% torchvision
    if %errorlevel% neq 0 (
        echo "ERROR: Failed to install torch==%torch_version%"
        exit /b 1
    )
    pip install -r requirements.txt
    if %errorlevel% neq 0 (
        echo "ERROR: Failed to install requirements.txt"
        exit /b 1
    )
    pip install -r test\requirements.txt
    if %errorlevel% neq 0 (
        echo "ERROR: Failed to install test\requirements.txt"
        exit /b 1
    )
    pip install setuptools wheel
    if %errorlevel% neq 0 (
        echo "ERROR: Failed to install setuptools wheel"
        exit /b 1
    )

    rem Install specific transformers version from CI matrix
    rem Note: transformers is NOT listed in requirements.txt or test/requirements.txt
    rem The version is determined by the CI workflow matrix
    if defined transformers_version (
        echo "Installing transformers==%transformers_version%..."
        pip install transformers==%transformers_version%
        if %errorlevel% neq 0 (
            echo "ERROR: Failed to install transformers==%transformers_version%"
            exit /b 1
        )
    ) else (
        echo "WARNING: transformers_version is not provided. Skipping transformers installation."
    )

    if defined onnxruntime_version (
        echo "Installing onnxruntime==%onnxruntime_version%..."
        pip install onnxruntime==%onnxruntime_version%
        if %errorlevel% neq 0 (
            echo "ERROR: Failed to install onnxruntime==%onnxruntime_version%"
            exit /b 1
        )
    )
    goto :eof

:verify_quark_basic_import
    rem Function to verify the basic import of quark. Takes no arguments

    rem `shift` must be called to remove the first argument (function name within this script) from %*
    shift
    echo "Calling %*"

    pushd .
    python -c "import torch;print(f'torch.cuda.is_available()={torch.cuda.is_available()}')"
    if %errorlevel% neq 0 (
        echo "ERROR: Failed to import torch"
        popd
        exit /b 1
    )
    python -c "import quark;print(f'quark.__version__={quark.__version__}')"
    if %errorlevel% neq 0 (
        echo "ERROR: Failed to import quark"
        popd
        exit /b 1
    )
    popd
    echo "Quark basic import test passed."
    goto :eof

:verify_quark_import_with_kernel_build
    rem Function to verify the import of quark with kernel build. Takes no arguments

    rem `shift` must be called to remove the first argument (function name within this script) from %*
    shift
    echo "Calling %*"

    pushd .
    if not exist "%VS_VCVARS_PATH%" (
        echo "ERROR: Visual Studio vcvars batch file not found at %VS_VCVARS_PATH%"
        popd
        exit /b 1
    )
    call "%VS_VCVARS_PATH%"
    if %errorlevel% neq 0 (
        echo "ERROR: Failed to initialize Visual Studio build environment"
        popd
        exit /b 1
    )
    python -c "import quark.torch.kernel; import quark.onnx.operators.custom_ops"
    if %errorlevel% neq 0 (
        echo "ERROR: Failed to import quark.torch.kernel or quark.onnx.operators.custom_ops"
        popd
        exit /b 1
    )
    popd
    echo "Quark import with kernel build test passed."
    goto :eof

:check_kernel_binaries
    rem Function to check if the kernel binaries exist. Takes one argument: extension_subdir (e.g. py311_cpu)

    rem `shift` must be called to remove the first argument (function name within this script) from %*
    shift
    echo "Calling %*"

    set extension_subdir=%~1
    set kernel_ext_dir=%LocalAppData%\torch_extensions\torch_extensions\Cache\%extension_subdir%\kernel_ext
    call :_check_file_exists %kernel_ext_dir%\kernel_ext.lib
    if %errorlevel% neq 0 (
        exit /b 1
    )
    call :_check_file_exists %WORKSPACE_ROOT_DIR%\quark\onnx\operators\custom_ops\lib\custom_ops.dll
    if %errorlevel% neq 0 (
        exit /b 1
    )
    @REM TODO: Uncomment the following line when the Windows build with GPU support is available
    @REM call :_check_file_exists %WORKSPACE_ROOT_DIR%\quark\onnx\operators\custom_ops\lib\custom_ops_gpu.dll
    goto :eof

:clean_quark_torch_extensions_cache
    rem Function to clear the torch_extensions cache. Takes no arguments

    rem `shift` must be called to remove the first argument (function name within this script) from %*
    shift
    echo "Calling %*"

    set kernel_ext_dir=%LocalAppData%\torch_extensions\
    echo "Cleaning the Quark's torch_extensions directory at %kernel_ext_dir%..."
    call :_delete_folder_if_exists %kernel_ext_dir%

    set custom_ops_dir="%WORKSPACE_ROOT_DIR%\quark\onnx\operators\custom_ops\lib"
    echo "Cleaning the Quark's custom ops at %custom_ops_dir%"
    call :_delete_file_if_exists %custom_ops_dir%\custom_ops.dll
    call :_delete_file_if_exists %custom_ops_dir%\custom_ops_gpu.dll
    goto :eof

:_delete_file_if_exists
    rem Function to delete a file if it exists. Takes one argument: file_path

    rem `shift` is not called because this function is called from other functions

    echo "Calling _delete_file_if_exists %*"
    set file_path=%1
    if exist "%file_path%" (
        echo "Deleting the file %file_path%..."
        del /s /q %file_path%
    ) else (
        echo "The file %file_path% does not exist. Skipping deletion."
    )
    goto :eof

:_delete_folder_if_exists
    rem Function to delete a folder if it exists. Takes one argument: folder_path

    rem `shift` is not called because this function is called from other functions

    echo "Calling _delete_folder_if_exists %*"
    set folder_path=%1
    if exist "%folder_path%" (
        echo "Deleting the folder %folder_path%..."
        rd /s /q %folder_path%
    ) else (
        echo "The folder %folder_path% does not exist. Skipping deletion."
    )
    goto :eof

:_check_file_exists
    rem Function to check if a file exists. Takes one argument: file_path

    rem `shift` is not called because this function is called from other functions

    echo "Calling _check_file_exists %*"
    set file_path=%1
    if not exist "%file_path%" (
        echo "ERROR: The file %file_path% does not exist."
        exit /b 1
    ) else (
        echo "The file %file_path% exists."
    )
    goto :eof

:install_quark_from_current_src
    rem Function to install quark from the current source. Takes one optional argument: editable_build
    rem When editable_build is provided and is "1", "true", or "yes", quark is installed in editable mode
    rem Otherwise, a wheel package is built and used to install quark

    rem `shift` must be called to remove the first argument (function name within this script) from %*
    shift
    echo "Calling %*"

    rem Convert editable_build to lowercase for case-insensitive comparison
    set editable_build=%~1
    for /f "tokens=* delims=" %%a in ('echo %editable_build%') do set editable_build_lower=%%a
    set editable_build_lower=%editable_build_lower: =%

    rem Select between editable build or package install
    if defined editable_build (
        if "%editable_build_lower%"=="1" (
            goto :editable_install
        ) else if "%editable_build_lower%"=="true" (
            goto :editable_install
        ) else if "%editable_build_lower%"=="yes" (
            goto :editable_install
        ) else (
            goto :package_install
        )
    )

    rem Common build steps
    cd %WORKSPACE_ROOT_DIR%
    set TEMP=C:\Temp
    if not exist "%VS_VCVARS_PATH%" (
        echo "ERROR: Visual Studio vcvars batch file not found at %VS_VCVARS_PATH%"
        exit /b 1
    )
    call "%VS_VCVARS_PATH%"
    if %errorlevel% neq 0 (
        echo "ERROR: Failed to initialize Visual Studio build environment"
        exit /b 1
    )

    :editable_install
        echo Installing quark in editable mode ***************************************************************************
        pip install -e .
        if %errorlevel% neq 0 (
            echo "ERROR: Failed to install quark in editable mode"
            exit /b 1
        )
        echo "Quark installed in editable mode"
        goto :set_quark_site_packages_directory

    :package_install
        echo "Installing quark in package mode"
        python setup.py sdist bdist_wheel -d output_whl
        if %errorlevel% neq 0 (
            echo "ERROR: Failed to build quark wheel package"
            exit /b 1
        )

        rem Get the full path of the wheel package
        for %%a in ("output_whl\*.whl") do (
            set amd_quark_wheel_full_path=%%~fa
        )
        if not defined amd_quark_wheel_full_path (
            echo "ERROR: No wheel package found in output_whl directory"
            exit /b 1
        )
        pip install %amd_quark_wheel_full_path%
        if %errorlevel% neq 0 (
            echo "ERROR: Failed to install quark wheel package"
            exit /b 1
        )
        echo "Quark installed in package mode"
        goto :set_quark_site_packages_directory

    rem Set the QUARK_SITE_PACKAGES_DIRECTORY environment variable to the site-packages directory of the current Python environment
    :set_quark_site_packages_directory
        for /f "delims=" %%i in ('python -c "import site; print(site.getsitepackages()[0])"') do set QUARK_SITE_PACKAGES_DIRECTORY=%%i
        if %errorlevel% neq 0 (
            echo "ERROR: Failed to get site-packages directory"
            exit /b 1
        )
        echo "Setting QUARK_SITE_PACKAGES_DIRECTORY=%QUARK_SITE_PACKAGES_DIRECTORY%\lib\site-packages env var"
        goto :eof
