.. Quark documentation master file, created by
   sphinx-quickstart on Fri Mar 15 17:12:07 2024.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

Welcome to Quark's regression result display page!
=================================
**Quark Regression** includes quantization tests of 4models and 11 quant configs, which is in examples/torch/language_modeling/internal_scripts/run_regression_testing_export.sh.
Regression history results are in https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/commits/gh-pages

The quant results are:

.. include::
   compared_result.md
   :literal:

The export results are:

.. include::
   export_result.md
   :literal:

Regression env is:

.. include::
   quant_env.md
   :literal:

.. toctree::
   :maxdepth: 1
   :caption: LogFiles:
   :glob:

   docs/*
