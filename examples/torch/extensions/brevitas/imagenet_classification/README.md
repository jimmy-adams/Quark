# Imagenet Classification Quantization

This folder includes examples running quantization for image classification models using Quark with Brevitas integration. This is adapted from the original [Brevitas imagenet examples](https://github.com/Xilinx/brevitas/tree/master/src/brevitas_examples/imagenet_classification/ptq).

## Requirements

```bash
pip install brevitas[vision]
```

## Example

This example applies PTQ quantization on torchvision ViT B32 model, and exports quantized model in ONNX QDQ format.

```bash
python main_quark.py --calibration-dir CALIBRATION_DIR --validation-dir VALIDATION_DIR --gpu 0 --export-onnx-qcdq --model-name vit_b_32
```

<!--
## License
Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
-->
