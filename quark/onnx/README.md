<div align="center">

# Quark

[![release](https://img.shields.io/badge/release-0.1.0-blue)](quark/version.txt)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![documentation](https://img.shields.io/badge/Quark-Documentation-blue)](https://pages.gitenterprise.xilinx.com/AMDNeuralOpt/Quark/docs)


<div align="left">

**Quark** is a deep learning model quantization toolkit for quantizing models from PyTorch, ONNX and other frameworks. It provides easy-to-use APIs for quantization and more advanced features than native frameworks, in support for multiple HW backends.

## Quark for ONNX

[![python](https://img.shields.io/badge/python-3.9%2B-green)](https://www.python.org/)
[![ONNXRuntime](https://img.shields.io/badge/onnxruntime-1.17.0%2B-green)](https://onnxruntime.ai/)

**Quark for ONNX** aims to provide developers with a flexible, efficient, and easy-to-use toolkit for quantizing deep learning models from ONNX. The tool is based on [Quantization Tool](https://github.com/microsoft/onnxruntime/tree/main/onnxruntime/python/tools/quantization) of ONNXRuntime and provides the key features as below:

+ Support symmetric/asymmetric post-training quantization (PTQ) strategies (dynamic/static PTQ), for various quantization levels (per tensor/channel/group) with multiple data types (uint32/int32/float16/bfloat16/int16/uint16/int8/uint8 and block floating-point).
+ Support multiple deployment targets, including NPU_CNN, NPU_Transformer and CPU.
+ Support configuring different calibration methods, including MinMax, Entropy, Percentile, NonOverflow and MinMSE.
+ Support various scale types, including float scale, int16 scale and power-of-2 scale.
+ Support advanced quantization algorithms, including **CLE**, **BiasCorrection**, **AdaQuant**, **AdaRound** and **SmoothQuant**.
+ Support custom operations running on Linux and Windows operating systems.

> **Note**:
> Details of key features can be found in the [User Guide](./docs/source/md_sources/user_guide.md). Details of verified models can be found in the [Language Model Examples](examples/torch/language_modeling/README.md). Check out our [FAQ](./docs/source/md_sources/faq.md) for more details.

### Resources

- [📖Documentation](https://pages.gitenterprise.xilinx.com/AMDNeuralOpt/Quark/docs): contains **APIs**, **User Guide** and other detailed information.
- [💡Examples](examples/onnx/image_classification/README.md)

### Installation

- [🛠️Installation Guide](docs/source/md_sources/install.md)

### Configurations

Configuration of quantization in `Quark for ONNX` is set by python `dataclass` because it is rigorous and can help users avoid typos. We provide a class `Config` in `quark.onnx.quantization.config` for configuration, as demonstrated in the example above. In `Config`, users should set certain instances (all instances are optional except `global_quant_config`):

+ `global_quant_config(QuantizationConfig)`: Global quantization configuration applied to the entire model.

The `Config` should be like:

```python
from quark.onnx.quantization.config import Config
config = Config(global_quant_config=...)
```
We defined some default global configrations, which can be got by the API `get_default_config_mapping` like this:
```python
from quark.onnx.quantization.config import get_default_config_mapping
config_mapping = get_default_config_mapping()
```
If you chosed one of the configrations, get it by the API `get_default_config_mapping` and use it as the global quantization configuration.
```python
from quark.onnx.quantization.config import get_default_config
quant_config = get_default_config('XINT8')
config = Config(global_quant_config=quant_config)
```

### APIs

**class** quark.onnx.quantization.api.ModelQuantizer(config: quark.onnx.quantization.config.Config)

The ModelQuantizer class provides an API for quantizing ONNX models. This class handles the configuration and processing of the model for quantization based on user-defined parameters. It is essential to ensure that the **config** provided has all necessary quantization parameters defined.

```python
quantize_model(model_input: str,
               model_output: str,
               calibration_data_reader: Union[CalibrationDataReader, None] = None)-> str:
```
This quantize_model function of the ModelQuantizer class aims to quantize the given ONNX model to optimize its performance and reduce its size. It accepts an input floating-point model path, an output quantized model path and an instance of calibration data reader. The function returns the path of the quantized model, which can be ignored if you had passed the model_output argument.

**Arguments**

* **model_input**: (String) The path for the float model.
* **model_output**: (String) The saving path for the quantized model.
* **calibration_data_reader**: (CalibrationDataReader or None) The calibration data reader is used to provide data necessary for calibration during the quantization process. The data reader should be a instance that was inherited from onnxruntime.quantization.calibrate.CalibrationDataReader, please refer to this [example](https://github.com/microsoft/onnxruntime-inference-examples/blob/main/quantization/image_classification/cpu/resnet50_data_reader.py) for its implementation. If passed None, the quantizer will create a data reader using random data automatically.

### Getting Started

After successfully installing the necessary packages, you can now proceed to run your first quantization program.

``` python
from quark.onnx import ModelQuantizer
from quark.onnx.quantization.config import (Config, get_default_config)

config = Config(global_quant_config=get_default_config('XINT8'))
quantizer = ModelQuantizer(config)
quantizer.quantize_model(input_model_path, output_model_path)
```

If the code runs successfully, the terminal will display `[QUARK-INFO]: Model quantization has been completed.`

## License
Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
