Activation/weight smoothing (SmoothQuant)
=========================================

Quark supports through ``quark.torch`` a pre-processing step called SmoothQuant, introduced in `SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models <https://arxiv.org/abs/2211.10438>`__. Other libraries (for example, Brevitas), refer to SmoothQuant as **activation equalization**.

The key idea of SmoothQuant is to apply a non-destructive rescaling on the weights and activations in order to balance out the distribution of the two. This means that SmoothQuant can be applied on a model alone, without quantization, and the model outputs would be identical to the original output.

This is for example useful when later applying quantization, where the quantization difficulty is effectively then balanced between weights and activations, which typically results in better quantization results than without applying this pre-processing step.

..
    TODO: This is only a short description, this documentation should be completed later.

.. tip::
    SmoothQuant has an hyperparameter ``alpha`` that specifies the balance between the quantization difficulty into weights and into activations.

    * When weight-only quantization is used after smoothing, ``alpha = 0.0`` is recommended to shift all the quantization difficulty from the weights into from the activations.
    * When activation-only quantization is used after smoothing, ``alpha = 1.0`` is recommended to shift all the quantization difficulty from the activations into the weights."
    * When both weights and activations are quantized after smoothing, ``alpha`` must be tuned, but SmoothQuant paper typically recommends a value between 0.4 and 0.9 depending on the model.

.. raw:: html

   <!-- 
   ## License
   Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
   -->