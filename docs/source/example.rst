Examples
========

.. contents::
    :local:

How to get the examples
-----------------------

Users can get the example code after downloading and unzipping ``quark.zip`` (referring to :doc:`Installation Guide <install>`). The example folder is in quark.zip.

   Directory Structure of the ZIP File:

   ::

         + quark.zip
            + quark.whl
            + examples    # HERE IS THE EXAMPLES
               + torch
                  + language_modeling
                  + diffusers
                  + ...
               + onnx
                  + image_classification
                  + language_models
                  + ... 
            + ...

Examples of Quark for Pytorch
-----------------------------

* :doc:`Language Model Quantization & Export <example_quark_torch_llm>`
* :doc:`Diffusion Model Quantization & Export <example_quark_torch_diffusers>`
* :doc:`Vision Model Quantization using Quark FX Graph Mode <example_quark_torch_vision>`
* :doc:`Extension for Pytorch-light (AMD internal project) <example_quark_torch_pytorch_light>`
* :doc:`Extension for Brevitas <example_quark_torch_brevitas>`


Examples of Quark for ONNX
--------------------------
   
* :doc:`Image Classification Quantization <example_quark_onnx_image_classification>`
* :doc:`Dynamic Quantization <example_quark_onnx_dynamic_quantization_opt>`
* :doc:`Fast Finetune AdaRound <example_quark_onnx_adaround>`
* :doc:`Fast Finetune AdaQuant <example_quark_onnx_adaquant>`
* :doc:`BFP Quantization <example_quark_onnx_BFP>`
* :doc:`Mixed Precision <example_quark_onnx_mixed_precision>`
* :doc:`Cross-Layer Equalization <example_quark_onnx_cle>`
* :doc:`GPTQ Quantization <example_quark_onnx_gptq>`
* :doc:`Int4WeightsOnly Quantization <example_quark_onnx_dynamic_quantization_llama2>`

.. raw:: html

   <!-- 
   ## License
   Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
   -->
