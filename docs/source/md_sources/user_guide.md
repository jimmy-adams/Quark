# User Guide

## Quark for PyTorch
There are several steps to quantize a floating-point model with `Quark for PyTorch`:

1. Load original float model
2. Set quantization configuration
3. Define dataloader
4. Use the Quark API to perform in-place replacement of the model's modules with quantized module.
5. (Optional) Export quantized model to other format such as ONNX

More details:

- [Quick Start Example](./pytorch/user_guide_quick_start.md)

- [Configuring Quark for PyTorch](./pytorch/user_guide_config_description.md)

- [Adding Calibration Datasets](./pytorch/user_guide_dataloader.md)

- [Exporting for ONNX & Json-Safetensors(vLLM Adopted)](./pytorch/user_guide_exporting.md)

- [Feature Description](./pytorch/user_guide_feature_description.md)


## Quark for ONNX
There are several steps to quantize a floatign point model with `Quark for ONNX`:

1. Load original float model
2. Set quantization configuration
3. Define datareader
4. Use the Quark API to perform in-place replacement of the model's modules with quantized module.

More details:

- [Quick Start Example](./onnx/user_guide_quick_start.md)

- [Configuring Quark for ONNX](./onnx/user_guide_config_description.md)

- [Adding Calibration Datasets](./onnx/user_guide_dataloader.md)

- [Feature Description](./onnx/user_guide_feature_description.md)

- [Supported Datatype and OpType](./onnx/user_guide_supported_optype_datatype.md)

- [Accuracy Improvement](./onnx/user_guide_accuracy_improvement.md) 

- [Optional Utilities](./onnx/user_guide_optional_utilities.md)

- [Tools](./onnx/user_guide_tools.md)

<!-- 
## License
Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
-->
