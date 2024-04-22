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

## License
 
Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
