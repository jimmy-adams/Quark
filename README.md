<div align="center">

# Quark

[![release](https://img.shields.io/badge/release-0.1.0-blue)](quark/version.txt)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![documentation](https://img.shields.io/badge/Quark-Documentation-blue)](https://pages.gitenterprise.xilinx.com/AMDNeuralOpt/Quark/)


<div align="left">

Quark is a deep learning model quantization toolkit for quantizing models from PyTorch, ONNX and other frameworks. It provides easy-to-use APIs for quantization and more advanced features than native frameworks, in support for multiple HW backends.

## Quark for Pytorch

[![python](https://img.shields.io/badge/python-3.9%2B-green)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-green)](https://pytorch.org/)

Quark-PyTorch aims to provide developers with a flexible, efficient, and easy-to-use toolkit for quantizing deep learning models from PyTorch. The current quantization method is based on PyTorch in-place operation replacement. In particular, the tool provides the key features and verified models as below:

- **Key Features**:
    + **Data Type**: Float16, Bfloat16, Int4, Uint4, Int8, FP8(e4m3fn)
    + **Quantization Strategies**: Weight-Only Post Training Quantization(PTQ), Dynamic PTQ, Static PTQ
    + **Quantization Scheme**: Per tensor, Per channel, Per group
    + **Symmetric**: Symmetric, Asymmetric
    + **Calibration method**: MinMax, Percentile, MSE
    + **Scaling Factor Data Type**: Float32, Float16, BFloat16
    + **KV-Cache Quant**: FP8 KV-Cache Quant
    + **In-Place Replace OP**: nn.Linear
    + **Pre-Quant Optimization**: SmoothQuant
    + **Quant Algorithm**: AWQ, GPTQ
    + **Export Format**: ONNX, Json-Safetensors(vLLM Adopted)
    + **Operating Systems**: Linux(ROCm, CUDA), Windows(CPU)
- **Verified models**:
    + **LLAMA 2**: meta-llama/Llama-2-7b-hf, meta-llama/Llama-2-70b-hf
    + **LLAMA 3**: meta-llama/Llama-3-8b-hf
    + **OPT**: facebook/opt-125m, facebook/opt-1.3b, facebook/opt-6.7b
    + **Qwen 1.5**: Qwen/Qwen1.5-0.5b, Qwen/Qwen1.5-7b

> **Note**:
> Details of key features can be found in the [User Guide](./docs/source/md_sources/user_guide.md#supported-features). Details of verified models can be found in the [Language Model Examples](examples/torch/language_modeling/README.md). Check out our [FAQ](./docs/source/md_sources/faq.md) for more details.

### Installation

- Install from whl (nightly version)

    1. Install [torch](https://pytorch.org/) and torchvision for the compute platform(CUDA, ROCM, CPU...). Version of torch >= 2.2.0.

    2. Download the `.whl` package from this [link](https://xcoartifactory/ui/native/uai-pip-local/com/amd/quark/main/nightly/), or acquire the `.whl` package from the `.tar` file.

    3. Install quark whl package by

        ```
        pip install [quark whl package].whl
        ```

    4. (Optional) Verify the installation. If the following command line does not report error, the installation is done.

        ```
            python -c "import quark"
        ```

    5. (Optional) Compile the `fast quantization kernels`. When using Quark's quantization APIs for the first time, it will compile the `fast quantization kernels` using your installed torch and CUDA if available. This process may take a few minutes but subsequent quantization calls will be much faster. To invoke this compilation now and check if it is successful, run the following command:

        ```bash
        python -c "import quark.torch.kernel"
        ```

> **Note**:
> Other methods of installation can be found at [Installation Guide](docs/source/md_sources/install.md).

### Getting Started

After successfully installing the necessary packages, you can now proceed to run your first quantization program.

``` python
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from quark.torch import AMDTorchQuantizer
from quark.torch.quantization.config.config import Config
from quark.torch.quantization.config.custom_config import DEFAULT_W_UINT4_PER_GROUP_CONFIG

model = AutoModelForCausalLM.from_pretrained("facebook/opt-125m").eval()
tokenizer = AutoTokenizer.from_pretrained("facebook/opt-125m")

text = "Hello, how are you?"
tokenized_outputs = tokenizer(text, return_tensors="pt")
calib_dataloader = DataLoader(tokenized_outputs['input_ids'])

quant_config = Config(global_quant_config=DEFAULT_W_UINT4_PER_GROUP_CONFIG)
quantizer = AMDTorchQuantizer(quant_config)
quant_model = quantizer.quantize_model(model, calib_dataloader)
```

If the code runs successfully, the terminal will display `[QUARK-INFO]: Model quantization has been completed.`

### Documentation

[Quark Documentation](https://pages.gitenterprise.xilinx.com/AMDNeuralOpt/Quark/) contains **APIs**, **User Guide** and other detailed information.

### Examples

- [Examples of large language models (LLMs) quantization](examples/torch/language_modeling/README.md)

## License
Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
