Examples
========

.. contents::
    :local:

How to get the examples
-----------------------

Users can get the example code after downloading and unzipping ``quark.zip`` (referring to `Installation Guide <install.rst>`__). The example folder is in quark.zip.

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

* `Language Model Quantization & Export <../../examples/torch/language_modeling/README.rst>`__
* `Diffusion Model Quantization & Export <../../examples/torch/diffusers/README.rst>`__
* `Vision Model Quantization using Quark FX Graph Mode <../../examples/torch/vision/README.rst>`__
* `Extension for Pytorch-light (AMD internal project) <../../examples/torch/extensions/pytorch_light/README.rst>`__
* `Extension for Brevitas <../../examples/torch/extensions/brevitas/README.rst>`__


Examples of Quark for ONNX
--------------------------
   
* `Image Classification Quantization <../../examples/onnx/image_classification/README.rst>`__
* `Dynamic Quantization <../../examples/onnx/dynamic_quantization/opt/README.rst>`__
* `Fast Finetune AdaRound <../../examples/onnx/accuracy_improvement/adaround/README.rst>`__
* `Fast Finetune AdaQuant <../../examples/onnx/accuracy_improvement/adaquant/README.rst>`__
* `BFP Quantization <../../examples/onnx/accuracy_improvement/BFP/README.rst>`__
* `Mixed Precision <../../examples/onnx/accuracy_improvement/mixed_precision/README.rst>`__
* `Cross-Layer Equalization <../../examples/onnx/accuracy_improvement/cle/README.rst>`__
* `GPTQ Quantization <../../examples/onnx/accuracy_improvement/gptq/README.rst>`__
* `Int4WeightsOnly Quantization <../../examples/onnx/int4_weights_only_quantization/llama2/README.rst>`__

.. raw:: html

   <!-- 
   ## License
   Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
   -->
