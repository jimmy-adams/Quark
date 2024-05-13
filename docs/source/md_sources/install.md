# Installation Guide

## Method 1: Install from whl (nightly version)

1. Install torch and torchvision for the compute platform(CUDA, ROCM, CPU...) by following this [guide](https://pytorch.org/). Version of torch >= 2.2.0.

2. Download whl package from this [link](https://xcoartifactory/ui/native/uai-pip-local/com/amd/quark/main/nightly/).

3. Install quark whl package by

    ```
    pip install [quark whl package].whl
    ```

4. (Optional) Verify the installation.
    
    If the following command line does not report error, the installation is done.

    ```
        python -c "import quark"
    ```

5. (Optional) Compile the `fast quantization kernels`

    When using Quark's quantization APIs for the first time, it will compile the `fast quantization kernels` using your installed torch and CUDA if available.
    This process may take a few minutes but subsequent quantization calls will be much faster.
    To invoke this compilation now and check if it is successful, run the following command:

    ```bash
    python -c "import quark.torch.kernel"
    ```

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

    ```
        python setup.py install
    ```

6. Verify the installation.
    
    If the following command line does not report error, the installation is done.

    ```
        python -c "import quark"
    ```

7. (Optional)Compile the `fast quantization kernels`

    When using Quark's quantization APIs for the first time, it will compile the `fast quantization kernels` using your installed torch and CUDA if available.
    This process may take a few minutes but subsequent quantization calls will be much faster.
    To invoke this compilation now and check if it is successful, run the following command:

    ```bash
    python -c "import quark.torch.kernel"
    ```