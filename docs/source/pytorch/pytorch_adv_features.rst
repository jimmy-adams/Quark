Advanced Features
=================

This page introduces some key features of Quark. Please refer to the 
`user guide <./user_guide.html>`__ for the more details of other features
of Quark.

-  :doc:`Bridge from Quark to llama.cpp <tutorial_gguf>`
-  :doc:`Using MX (Microscaling) with Quark <tutorial_mx>`
-  :doc:`Two level quantization formats (MX4, MX6, MX9: shared MicroeXponents) <mx_shared_microexponents>`
-  :doc:`Activation/weight smoothing (SmoothQuant) <smoothquant>`

Debugging quantization degradation
----------------------------------

``quark.torch`` provides a tool to analyze the quantization error of each of the quantized layers in a given model. Please refer to :doc:`Debugging quantization degradation in Quark <debug>`.

.. raw:: html

   <!-- 
   ## License
   Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
   -->