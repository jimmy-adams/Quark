.. Quark documentation master file, created by
   sphinx-quickstart on Fri Mar 15 17:12:07 2024.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

Welcome to Quark's regression result display page!
==================================================

Regression history results are in https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/commits/gh-pages.

Result Overview:

.. include::
   overview.md
   :literal:

Consolidated Results:

The detailed consolidated results are available in the attached Excel file (torch_reg_results.xlsx) which includes:

- LLM Total Configuration
- LLM Results (Quant, HF Export, ONNX Export, GGUF Export)
- Vision Results (PTQ & QAT)
- Diffusers Results (clip_score & fid)
- Error cases and differences for each module

Regression environment:

.. include::
   quant_env.md
   :literal:

.. toctree::
   :maxdepth: 1
   :caption: LogFiles:
   :glob:

   docs/*
