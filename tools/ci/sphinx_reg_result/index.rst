.. Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.

.. Quark documentation master file, created by
   sphinx-quickstart on Fri Mar 15 17:12:07 2024.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

Welcome to Quark's regression result display page!
==================================================

**Quark Regression** includes quantization tests of 4models and 11 quant configs, which is
in `examples/torch/language_modeling/internal_scripts/run_regression_testing_export.sh`.
Regression history results are in https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/commits/gh-pages.

Result Overview:

.. include::
   overview.md
   :literal:

Result Details:

# 1. torch/language_modeling/llm_ptq Quant results:

.. include::
   llm_compared_acc.md
   :literal:

# 2. torch/language_modeling/llm_ptq Export results:

.. include::
   llm_export_result.md
   :literal:

# 3. torch/vision Quant results:

.. include::
   vision_compared_acc.md
   :literal:

# 4. torch/diffusers Quant results:

.. include::
   diffusers_compared_acc.md
   :literal:

# 5. Regression environment:

.. include::
   quant_env.md
   :literal:

.. toctree::
   :maxdepth: 1
   :caption: LogFiles:
   :glob:

   docs/*
