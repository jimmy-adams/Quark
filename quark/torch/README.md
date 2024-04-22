# Quark for PyTorch

The Quark-PyTorch aims to provide developers with a flexible, efficient, and easy-to-use toolkit for quantizing deep learning models from PyTorch. The current quantization method is based on PyTorch in-place operation replacement.

## Installation

#### Install from source code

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

Note: Further installation methods can be found under [Installation Guide](../../docs/source/md_sources/install.md).

## Supported Features

| Feature Name           | Feature Value                                        |
| ---------------------- | ---------------------------------------------------- |
| Data Type              | Float16 / Bfloat16 / Int4 / Uint4 / Int8/ FP8(e4m3fn)|
| Quant Type             | Static quant / Dynamic quant / Weight only quant     |
| Quant Scheme           | Per tensor / Per channel / Per group                 |
| Symmetric              | Symmetric / Asymmetric                               |
| Calibration method     | Maxmin                                               |
| Scale Type             | Float32 / Float16                                    |
| KV-Cache Quant         | FP8 KV-Cache Quant                                   |
| In-Place Replace OP    | nn.Linear                                            |
| Pre-Quant Optimization | SmoothQuant                                          |
| Quant Algorithm        | AWQ / GPTQ                                           |
| Export Format          | ONNX / SafeTensors                                   |
| Computing platform     | ROCm / CUDA / CPU                                    |
| Operating Systems      | Windows / Linux                                      |

## Documentation

- [Quick Start](../../docs/source/md_sources/quick_start.md )
- [Examples](../../docs/source/md_sources/example.md)
- [Installation Guide](../../docs/source/md_sources/install.md)

## Supported Model

- [LLM Model List](../../examples/torch/language_modeling/README.md#models-supported)

## License

Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
