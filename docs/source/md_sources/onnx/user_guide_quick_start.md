# Quark for ONNX - Quick Start

### (Optional) Exporting PyTorch Models to ONNX 

***Please skip this step if you already have the onnx format model.***

For PyTorch models, it is recommended to use the TorchScript-based onnx exporter for exporting ONNX models. Please refer to the [PyTorch documentation for guidance](https://pytorch.org/docs/stable/onnx_torchscript.html#torchscript-based-onnx-exporter). 

Tips:
1. Before exporting, please perform the model.eval().
2. Models with opset 17 are recommended.
3. For NPU_CNN platforms, dynamic input shapes are currently not supported and only a batch size of 1 is allowed. Please ensure that the shape of input is a fixed value, and the batch dimension is set to 1.

Example code:
```python
torch.onnx.export(
    model,
    input,
    model_output_path,
    opset_version=17,
    input_names=['input'],
    output_names=['output'],
)
```

* **Opset Versions**: Models with opset 17 are recommended. Models must be opset 10 or higher to be quantized. Models with opset lower than 10 should be reconverted to ONNX from their original framework using a later opset. Alternatively, you can refer to the usage of the version converter for [ONNX Version Converter](https://github.com/onnx/onnx/blob/main/docs/VersionConverter.md). Opset 10 does not support some node fusions and may not get the best performance. We recommend to update the model to opset 17 for better performance. Moreover, per channel quantization is supported for opset 13 or higher versions.

* **Large Models > 2GB**: Due to the 2GB file size limit of Protobuf, for ONNX models exceeding 2GB, additional data will be stored separately. Please ensure that the .onnx file and the data file are placed in the same directory. Also, please set the use_external_data_format parameter to True for large models when quantizing.

### Post-Training Quantization(PTQ)

The post-training quantization process is a process to convert the pretrained deep learning models from higher precision (e.g., 32-bit floating-point) to lower precision (e.g., 8-bit integers). This reduces the memory requirements and computational complexity of the model. It needs a set of representative data (called calibration data) to calculate the quantize parameters for the activation tensors. Here is an example of running PTQ with NPU_CNN configurations. We also support quantization without real calibration data for rapid validation of deployment or performance benchmarking.

```python
import quark.onnx

quark.onnx.quantize_static(
    model_input,
    model_output,
    calibration_data_reader, # Set calibration_data_reader=None to do random data quantization
    calibration_data_path=None,
    quant_format=quark.onnx.QuantFormat.QDQ,
    calibrate_method=quark.onnx.PowerOfTwoMethod.MinMSE,
    activation_type=quark.onnx.QuantType.QUInt8,
    weight_type=quark.onnx.QuantType.QInt8,
    enable_npu_cnn=True,
    extra_options={'ActivationSymmetric':True}
)
```


### Recommended Configurations

#### Configurations For NPU_CNN  

For CNN-based models, this configuration used power-of-2 scale, symmeric activation, symmetric weights and applied operation approximation and constraints adaptation for NPU_CNN targets.

```python
from quark.onnx import ModelQuantizer, PowerOfTwoMethod, QuantType
from quark.onnx.quantization.config.config import Config, QuantizationConfig

quant_config = QuantizationConfig(calibrate_method=PowerOfTwoMethod.MinMSE,
                                  activation_type=QuantType.QUInt8,
                                  weight_type=QuantType.QInt8,
                                  enable_npu_cnn=True,
                                  extra_options={'ActivationSymmetric': True})
config = Config(global_quant_config=quant_config)

quantizer = ModelQuantizer(config)
quantizer.quantize_model(input_model_path, output_model_path, calibration_data_reader=None)
```

#### Configurations For NPU_Transformer 

For Transformer-based models, this configuration used float scale, asymmeric activation, symmetric weights for NPU_Transformer targets.

```python
from quark.onnx import ModelQuantizer, CalibrationMethod, QuantType
from quark.onnx.quantization.config.config import Config, QuantizationConfig

quant_config = QuantizationConfig(calibrate_method=CalibrationMethod.MinMax,
                                  activation_type=QuantType.QInt8,
                                  weight_type=QuantType.QInt8,
                                  enable_npu_transformer=True)
config = Config(global_quant_config=quant_config)

quantizer = ModelQuantizer(config)
quantizer.quantize_model(input_model_path, output_model_path, calibration_data_reader=None)
```

#### Configurations For CPU  

This configuration is used to accelerate inference on CPU. It used float scale, asymmeric activation, symmetric weights and bias. It quantized activation to Uint8, weights to Int8 while biases to Int32.

```python
from quark.onnx import ModelQuantizer, CalibrationMethod, QuantType
from quark.onnx.quantization.config.config import Config, QuantizationConfig

quant_config = QuantizationConfig(calibrate_method=CalibrationMethod.MinMax,
                                  activation_type=QuantType.QUInt8,
                                  weight_type=QuantType.QInt8)
config = Config(global_quant_config=quant_config)

quantizer = ModelQuantizer(config)
quantizer.quantize_model(input_model_path, output_model_path, calibration_data_reader=None)
```

<!--
## License
Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
-->
