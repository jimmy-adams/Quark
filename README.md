<div align="center">

# Quark

[![release](https://img.shields.io/badge/release-0.1.0-blue)](quark/version.txt)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![documentation](https://img.shields.io/badge/Quark-Documentation-blue)](https://pages.gitenterprise.xilinx.com/AMDNeuralOpt/Quark/docs)


<div align="left">

**Quark** is a deep learning model quantization toolkit for quantizing models from PyTorch, ONNX and other frameworks. It provides easy-to-use APIs for quantization and more advanced features than native frameworks, in support for multiple HW backends.

## Quark for Pytorch

[![python](https://img.shields.io/badge/python-3.9%2B-green)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-green)](https://pytorch.org/)

**Quark for PyTorch** aims to provide developers with a flexible, efficient, and easy-to-use toolkit for quantizing deep learning models from PyTorch. The current quantization method is based on PyTorch in-place operator replacement. In particular, the tool provides the key features and verified models as below:

+ Support symmetric/asymmetric post-training quantization (PTQ) strategies (weight-only/dynamic/ static PTQ), for various quantization levels (per tensor/channel/group) with multiple data types (float16/bfloat16/int4/uint4/int8/fp8 (e4m3fn)).
+ Support **configuring calibration methods**, including MinMax, Percentile, and MSE.
+ Support **kv-cache** quantization for large language models.
+ Support advanced quantization algorithms, including **SmoothQuant**, **AWQ**, and **GPTQ**, for uint4 quantization on GPU.
+ Support exporting quantized models to **ONNX** and **vLLM-adopted** JSON-safetensors format.
+ Support operation on Linux (GPU mode) and Windows (CPU mode) operating systems.
+ Provide examples for LLM models, such as OPT, **Llama 2**, **Llama 3**, **Qwen1.5** models with typical datasets, such as "pileval", "wikitext". Users can set up their own models and add custom datasets.

> **Note**:
> Details of key features can be found in the [User Guide](./docs/source/md_sources/user_guide.md). Details of verified models can be found in the [Language Model Examples](examples/torch/language_modeling/README.md). Check out our [FAQ](./docs/source/md_sources/faq.md) for more details.

### Resources

- [📖Documentation](https://pages.gitenterprise.xilinx.com/AMDNeuralOpt/Quark/docs): contains **APIs**, **User Guide** and other detailed information.
- [💡Examples](examples/torch/language_modeling/README.md)

### Installation

- [🛠️Installation Guide](docs/source/md_sources/install.md)

### Getting Started

After successfully installing the necessary packages, you can now proceed to run your first quantization program.

``` python
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from quark.torch import ModelQuantizer
from quark.torch.quantization.observer.observer import PerGroupMinMaxObserver
from quark.torch.quantization.config.type import Dtype, ScaleType, RoundType, QSchemeType
from quark.torch.quantization.config.config import Config, QuantizationSpec, QuantizationConfig
from quark.torch.quantization.config.custom_config import DEFAULT_W_UINT4_PER_GROUP_CONFIG

model = AutoModelForCausalLM.from_pretrained("facebook/opt-125m").eval()
tokenizer = AutoTokenizer.from_pretrained("facebook/opt-125m")

text = "Hello, how are you?"
tokenized_outputs = tokenizer(text, return_tensors="pt")
calib_dataloader = DataLoader(tokenized_outputs['input_ids'])

DEFAULT_UINT4_PER_GROUP_ASYM_SPEC = QuantizationSpec(dtype=Dtype.uint4,
                                                     observer_cls=PerGroupMinMaxObserver,
                                                     symmetric=False,
                                                     scale_type=ScaleType.float,
                                                     round_method=RoundType.half_even,
                                                     qscheme=QSchemeType.per_group,
                                                     ch_axis=1,
                                                     is_dynamic=False,
                                                     group_size=128)
DEFAULT_W_UINT4_PER_GROUP_CONFIG = QuantizationConfig(weight=DEFAULT_UINT4_PER_GROUP_ASYM_SPEC)
quant_config = Config(global_quant_config=DEFAULT_W_UINT4_PER_GROUP_CONFIG)

quantizer = ModelQuantizer(quant_config)
quant_model = quantizer.quantize_model(model, calib_dataloader)
```

If the code runs successfully, the terminal will display `[QUARK-INFO]: Model quantization has been completed.`

## License
Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
