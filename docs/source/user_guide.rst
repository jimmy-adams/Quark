User Guide
==========

Quark for PyTorch
-----------------

There are several steps to quantize a floating-point model with
``Quark for PyTorch``:

1. Load original float model
2. Set quantization configuration
3. Define dataloader
4. Use the Quark API to perform in-place replacement of the model's modules with quantized module.
5. (Optional) Export quantized model to other format such as ONNX

More details:
   
* :doc:`Configuring Quark for PyTorch <./pytorch/user_guide_config_description>`
* :doc:`Adding Calibration Datasets <./pytorch/user_guide_dataloader>`
* :doc:`Exporting & Saving & Loading <./pytorch/user_guide_output>`
* :doc:`Feature Description <./pytorch/user_guide_feature_description>`

.. _quark-onnx-user-guide:

Quark for ONNX
--------------

There are several steps to quantize a floating-point model with
``Quark for ONNX``:

1. Load original float model
2. Set quantization configuration
3. Define datareader
4. Use the Quark API to perform in-place replacement of the model's modules with quantized module.

More details:

* :doc:`Configuring Quark for ONNX <./onnx/user_guide_config_description>`
* :doc:`Adding Calibration Datasets <./onnx/user_guide_datareader>`
* :doc:`Feature Description <./onnx/user_guide_feature_description>`
* :doc:`Supported Data Type and Op Type <./onnx/user_guide_supported_optype_datatype>`
* :doc:`Accuracy Improvement <./onnx/user_guide_accuracy_improvement>`
* :doc:`Optional Utilities <./onnx/user_guide_optional_utilities>`
* :doc:`Tools <./onnx/user_guide_tools>`

.. raw:: html

   <!-- 
   ## License
   Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
   -->
