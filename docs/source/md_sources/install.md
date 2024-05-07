# Installation Guide

## Method 1: Install from pypi

Coming soon.

## Method 2: Install from source code

1. Install Anaconda by following this [guide](https://www.anaconda.com/). Then create and activate a conda environment using the command below:
    ```
        conda create -n quark python=3.9
        conda activate quark
    ```

2. Install torch and torchvision for the compute platform(CUDA, ROCM, CPU...) by following this [guide](https://pytorch.org/). Version of torch >= 2.2.0.

3. Download and open repository 
    ```
    git clone https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark.git
    cd Quark
    ```

4. Install other dependencies.
    ```
        pip install -r requirements.txt
    ```

5. Install the main component.

    For user NOT change the code frequently, install with commands:

    ```
        python setup.py install
    ```

    For user change the code frequently, install with commands:
    
    ```
        python setup.py develop
    ```

6. Verify the installation.
If the following command line does not report error, the installation is done.

    ```
        python -c "import quark"
    ```

7. Additional settings for Windows.

    To ensure a proper installation of Windows dependencies, follow these steps:

    1. **Install Visual Studio 2017**:
    Please ensure that you have [Visual Studio 2017](https://visualstudio.microsoft.com/zh-hans/downloads/) installed on your system. If you prefer not to install the full Visual Studio IDE, you also have the option to install the 'Desktop development with C++' workload separately. To do so, please visit the [Visual Studio Downloads](https://visualstudio.microsoft.com/downloads/#build-tools-for-visual-studio-2022) page, scroll down to the 'Tools for Visual Studio' section under 'All Downloads,' and select the 'Build Tools for Visual Studio 2022' download. This action will trigger the Visual Studio Installer, which will present a dialog displaying the available Visual Studio Build Tools workloads. Please check the 'Desktop development with C++' workload and proceed to select 'Install'.

    2. **Configure `cl.exe` Path**:
    [cl.exe](https://learn.microsoft.com/en-us/cpp/build/reference/compiler-options?view=msvc-170) is a critical tool controlling Microsoft C/C++ compilers and linker. You must [add](https://learn.microsoft.com/en-us/previous-versions/office/developer/sharepoint-2010/ee537574(v=office.14)) the path to `cl.exe` to your system's PATH variable. Here's how to do it:

        - Right-click on the Start Button.
        - Select "System" from the context menu.
        - Click on "Advanced system settings."
        - Navigate to the "Advanced" tab.
        - Click on "Environment Variables..."
        - Locate the variable named "Path" and click "Edit..."
        - Add the path to the folder containing `cl.exe` to your PATH variable.

    3. **Install Ninja**:
    Install Ninja using pip by running the following command:
    ```
    pip install ninja
    ```

    When executing the commands `python setup.py install` or `python setup.py develop`, you might encounter the error message `OSError: symbolic link privilege not held.` To address this issue, it is necessary to run the terminal with administrator privileges.

