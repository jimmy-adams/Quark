Getting Started with Quark for ONNX
===================================

Here is an example of running a quantization with the ``U8S8_AAWS`` configuration profile. 

We also support quantization without real calibration data for rapid validation of deployment or performance benchmarking. Detailed explanations for each step will be provided on other chapter of the User Guide.

The following example is using the Resnet50 model from the `ONNX Model Zoo <https://github.com/onnx/models>`__

.. code-block:: python

   from onnxruntime.quantization.calibrate import CalibrationDataReader
   from quark.onnx.quantization.config import (Config, get_default_config)
   from quark.onnx import ModelQuantizer

   # 1. Set Model
   # The input_model_path is the path to the floating point model to be quantized. 
   # The output_model_path is the path where the quantized model will be saved.
   input_model_path = "./models/resnet50-v-1-7.onnx"
   output_model_path = "./models/quantized/resnet50-17_quark.onnx"

   # 2. Set Calibration Dataset for static quantization
   # Instance of CalibrationDataReader. When the data reader is None, the quantizer may use random data for calibration by setting `quant_config.extra_options['UseRandomData'] = True`, but this is not recommended.
   data_reader = None

   # 3. Set quantization configuration
   quant_config = Config(global_quant_config=get_default_config("U8S8_AAWS"))
   quantizer = ModelQuantizer(quant_config)

   # 5. Quantize the ONNX model
   quantizer.quantize_model(input_model_path, output_model_path, data_reader)

To define a calibration dataset for static quantization, one can refer to :doc:`this documentation <./user_guide_datareader>`.

.. raw:: html

   <!--
   ## License
   Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
   -->
