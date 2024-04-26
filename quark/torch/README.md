<div align="center">

# Quark for PyTorch

[![python](https://img.shields.io/badge/python-3.9%2B-blue)](https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-blue)](https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark)
[![license](https://img.shields.io/badge/license-MIT-blue)](https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/blob/main/LICENSE)
[![version](https://img.shields.io/badge/version-0.1.0-green)](https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/blob/main/quark/version.txt)

[Documentations](https://pages.gitenterprise.xilinx.com/AMDNeuralOpt/Quark/)&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;
[LLMs Recipes](./../../examples/torch/language_modeling/)&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;
[User Guide](./../../docs/source/md_sources/user_guide.md)

<div align="left">

The Quark-PyTorch aims to provide developers with a flexible, efficient, and easy-to-use toolkit for quantizing deep learning models from PyTorch. The current quantization method is based on PyTorch in-place operation replacement.

## Supported Features

| Feature Name           | Feature Value                                        |
| ---------------------- | ---------------------------------------------------- |
| Data Type              | Float16 / Bfloat16 / Int4 / Uint4 / Int8/ FP8(e4m3fn)|
| Quant Type             | Static quant / Dynamic quant / Weight only quant     |
| Quant Scheme           | Per tensor / Per channel / Per group                 |
| Symmetric              | Symmetric / Asymmetric                               |
| Calibration method     | Maxmin / Percentile                                  |
| Scale Type             | Float32 / Float16                                    |
| KV-Cache Quant         | FP8 KV-Cache Quant                                   |
| In-Place Replace OP    | nn.Linear                                            |
| Pre-Quant Optimization | SmoothQuant                                          |
| Quant Algorithm        | AWQ / GPTQ                                           |
| Export Format          | ONNX / SafeTensors                                   |
| Computing platform     | ROCm / CUDA / CPU                                    |
| Operating Systems      | Windows / Linux                                      |

## Supported Models

### Language Models

| Model Family | Model Name              | FP16    | BFP16   | FP8(+FP8_KV_CACHE) | W_UIN4(Per group)+A_BF16(+AWQ/GPTQ) | INT8    | SmoothQuant | FP8 SafeTensors Export | INT8 ONNX Export |
| ------------ | ----------------------- | ------- | ------- | ------------------ | ----------------------------------- | ------- | ----------- | ---------------------- | ---------------- |
| LLAMA 2      | meta-llama/Llama-2-*-hf | &check; | &check; | &check;            | &check;                             | &check; | &check;     | &check;                | &check;          |
| LLAMA 3      | meta-llama/Llama-3-*-hf | &check; | &check; | &check;            | &check;                             | &check; | &check;     | &check;                | &check;          |
| OPT          | facebook/opt-*          | &check; | &check; | &check;            | &check;                             | &check; | &check;     | &times;                | &check;          |
| Qwen 1.5     | Qwen/Qwen1.5-*          | &check; | &check; | &check;            | &check;                             | &check; | &check;     | &times;                | &check;          |

## Installation

- [Installation Guide](../../docs/source/md_sources/install.md).

## Quick Start

Setting up the environment by following the [Installation Guide](install.md). After successfully installing the necessary packages, you can now proceed to run your first quantization program.

``` python
# 1. Set model
from transformers import AutoModelForCausalLM, AutoTokenizer
model = AutoModelForCausalLM.from_pretrained("facebook/opt-125m")
model.eval()
tokenizer = AutoTokenizer.from_pretrained("facebook/opt-125m")

# 2. Set quantization configuration
from quark.torch.quantization.config.config import Config

# 2-1. For weight only quantization, please uncomment the following 2 lines.
from quark.torch.quantization.config.custom_config import DEFAULT_W_UINT4_PER_GROUP_CONFIG
quant_config = Config(global_quant_config=DEFAULT_W_UINT4_PER_GROUP_CONFIG)

# 2-2. For dynamic quantization, please uncomment the following 2 lines.
# from quark.torch.quantization.config.custom_config import DEFAULT_W_INT8_A_INT8_PER_TENSOR_DYNAMIC_CONFIG
# quant_config = Config(global_quant_config=DEFAULT_W_INT8_A_INT8_PER_TENSOR_DYNAMIC_CONFIG)

# 2-3. For static quantization , please uncomment the following 2 lines.
# from quark.torch.quantization.config.custom_config import DEFAULT_W_FP8_A_FP8_PER_TENSOR_CONFIG
# quant_config = Config(global_quant_config=DEFAULT_W_FP8_A_FP8_PER_TENSOR_CONFIG)

# 3. Define calibration dataloader
from torch.utils.data import DataLoader
text = "Hello, how are you?"
tokenized_outputs = tokenizer(text, return_tensors="pt")
calib_dataloader = DataLoader(tokenized_outputs['input_ids'])

# 4. In-place replacement with quantized modules in model
from quark.torch import AMDTorchQuantizer
quantizer = AMDTorchQuantizer(quant_config)
quant_model = quantizer.quantize_model(model, calib_dataloader)

# --------------------------------------------------------------------------
# Terminal output :

# [QUARK-INFO]: Configuration checking start.

# [QUARK-INFO]: Configuration checking end. The configuration is effective. This is weight only quantization.

# [QUARK-INFO]: In-place OPs replacement start.
# 100%|███████████████████████████████████████| 140/140 [00:00<00:00, 160.83it/s]

# [QUARK-INFO]: In-place OPs replacement end.

# [QUARK-INFO]: Weight only quantization start.

# [QUARK-INFO]: Weight only quantization end.
# --------------------------------------------------------------------------
```

We offer three distinct quantization strategies tailored to meet the requirements of various HW backends:

1. Weight-Only Quantization

2. Dynamic Quantization

2. Static Quantization

The strategies share the same user API. Users simply need to set the strategy through the quantization configuration, as demonstrated in the example above.

Note: Further configuration and dataloader setting instruction can be found under [User Guide](user_guide.md).

## Examples

- [Language Model Quantization & Export](../../examples/torch/language_modeling/)
