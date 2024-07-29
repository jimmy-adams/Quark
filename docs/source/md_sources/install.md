# Installation Guide

## Prerequisites

1. Python 3.9 is required.
2. Install [PyTorch](https://pytorch.org/) for the compute platform(CUDA, ROCM, CPU...). Version of torch >= 2.2.0.
3. Install [ONNX](https://onnx.ai/) of version >= 1.12.0, [ONNX Runtime](https://onnxruntime.ai/) of version ~= 1.17.0, [onnxruntime-extensions](https://onnxruntime.ai/docs/extensions/) of version >= 0.4.2

## Installation

### Install from ZIP

1. Download the [📥quark.zip](https://xcoartifactory/ui/native/uai-pip-local/com/amd/quark/main/nightly/). Extract the downloaded zip file and there is a whl package in it.

2. Install quark whl package by

    ```bash
    pip install [quark whl package].whl
    ```


### Install from source code

1. Download and open repository 
    ```bash
    git clone https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark.git
    cd Quark
    ```

2. Install other dependencies.
    ```bash
    pip install -r requirements.txt
    ```

3. Install the main component.

    ```bash
    pip install -e .
    ```

## Installation Verification

1. (Optional) Verify the installation by running `python -c "import quark"`. If it does not report error, the installation is done.
2. (Optional) Compile the `fast quantization kernels`. When using Quark's quantization APIs for the first time, it will compile the `fast quantization kernels` using your installed Torch and CUDA if available. This process may take a few minutes but subsequent quantization calls will be much faster. To invoke this compilation now and check if it is successful, run the following command:

    ```bash
    python -c "import quark.torch.kernel"
    ```
3. (Optional) Verify the Quark ONNX installation by running `python -c "import quark.onnx"`. If it does not report error, the installation is done.

<!-- 
## License
Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
-->
