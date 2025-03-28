Quark
=====

.. image:: https://img.shields.io/badge/license-MIT-blue
   :target: LICENSE
.. image:: https://img.shields.io/badge/python-3.9%2B-green
   :target: https://www.python.org/
.. image:: https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/actions/workflows/nightly_main_reg.yml/badge.svg
   :target: https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/actions/workflows/nightly_main_reg.yml

**Quark** is a comprehensive cross-platform toolkit designed to simplify and enhance the quantization of deep learning models. Supporting both PyTorch and ONNX models, Quark empowers developers to optimize their models for deployment on a wide range of hardware backends, achieving significant performance gains without compromising accuracy.

Quark for PyTorch: Flexible and Efficient Quantization for PyTorch Models
-------------------------------------------------------------------------

Quark for PyTorch provides developers with a flexible, efficient, and easy-to-use toolkit for quantizing deep learning
models from PyTorch. The current quantization method is based on PyTorch in-place operator replacement.
In particular, the tool provides the key features and verified models as below:

Key Features
^^^^^^^^^^^^

* **Comprehensive Quantization Support**:
   - **Eager Mode Post-Training Quantization (PTQ):** Quantize pre-trained models without the need for retraining data.
   - **FX Graph Mode PTQ and Quantization-Aware Training (QAT):** Optimize models during training for superior accuracy on quantized hardware.
   - **Optimized QAT Methods:** Support Trained Quantization Thresholds For Accurate And Efficient Fixed-Point Inference Of Deep Neural Networks (TQT), Learned Step Size Quantization (LSQ) for better QAT result.
   - **Flexible Quantization Strategies:** Choose from symmetric/asymmetric, weight-only/static/dynamic quantization, and various quantization levels (per tensor/channel) to fine-tune performance and accuracy trade-offs.
   - **Extensive Data Type Support:** Quantize models using a wide range of data types, including `float16`, `bfloat16`, `int4`, `uint4`, `int8`, `fp8 (e4m3fn and e5m2)`, Shared Micro exponents with Multi-Level Scaling (`MX6`, `MX9`), and `Microscaling (MX)` data types with `int8`, `fp8_e4m3fn`, `fp8_e5m2`, `fp4`, `fp6_e3m2`, and `fp6_e2m3` elements.
   - **Configurable Calibration Methods:** Optimize quantization accuracy with `MinMax`, `Percentile`, and `MSE` calibration methods.
* **Advanced Capabilities:**
   - **Large Language Model Optimization:** Specialized support for quantizing large language models with `kv-cache` quantization.
   - **Cutting-Edge Algorithms:** Leverage state-of-the-art algorithms like `SmoothQuant`, `AWQ`, and `GPTQ` for `uint4` quantization on GPUs, achieving optimal performance for demanding tasks.
* **Seamless Integration and Deployment:**
   - **Export to multiple formats:** Export quantized models to `ONNX`, `JSON-safetensors`, and `GGUF` formats for deployment on a wide range of platforms.
   - **APL Integration:** Seamlessly integrate with AMD Pytorch-light (APL) for optimized performance on AMD hardware, to provide `INT-K`, `BFP16`, and `BRECQ` support.
   - **Experimental Brevitas Integration:** Explore seamless integration with Brevitas for quantizing Stable Diffusion and ImageNet classification models.
* **Examples included:** Benefit from practical examples for LLM models, SDXL models (Eager Mode), and CNN models (FX Graph Mode), accelerating your quantization journey.
* **Cross-Platform Support:** Develop and deploy on both Linux (CPU and GPU) and Windows (CPU mode) operating systems.

Quark for ONNX: Streamlined Quantization for ONNX models
--------------------------------------------------------

Quark for ONNX leverages the power of the ONNX Runtime Quantization tool,
providing a robust and flexible solution for quantizing ONNX models.

Key Features
^^^^^^^^^^^^

* **Comprehensive Quantization Support**:
   - **Post-Training Quantization (PTQ):** Quantize pre-trained models without the need for retraining data.
   - **Flexible Quantization Strategies:** Choose from symmetric/asymmetric, weight-only/static/dynamic quantization, and various quantization levels (per tensor/channel) to fine-tune performance and accuracy trade-offs.
   - **Extensive Data Type Support:** Quantize models using a wide range of data types, including `uint32`, `int32`, `float16`, `bfloat16`, `int16`, `uint16`, `int8`, `uint8`, Block Floating Point (`BFP16`), Shared Micro exponents with Multi-Level Scaling (`MX4`, `MX6`, `MX9`) and `Microscaling (MX)` data types with `int8`, `fp8_e4m3fn`, `fp8_e5m2`, `fp4`, `fp6_e3m2`, and `fp6_e2m3` elements.
   - **Configurable Calibration Methods:** Optimize quantization accuracy with `MinMax`, `Entropy`, `Percentile`, `NonOverflow` and `MinMSE` calibration methods.
* **Advanced Capabilities:**
   - **Multiple Deployment Targets:** Target a variety of hardware platforms, including `NPU_CNN`, `NPU_Transformer`, and `CPU`.
   - **Cutting-Edge Algorithms:** Leverage state-of-the-art algorithms like `SmoothQuant`, `CLE`, `BiasCorrection`, `AdaQuant`, `AdaRound`, and `GPTQ` achieving optimal performance for demanding tasks.
   - **Flexible Scale Types:** Support quantization with `float scale`, `int16 scale`, and `power-of-two scale` options.
   - **Automatic Mixed Precision:**  Achieve an optimal balance between accuracy and performance through automatic mixed precision.

For further details on the features and capabilities of Quark, please refer to the
`📖Documentation <https://quark.docs.amd.com>`__,
`💡Pytorch examples <https://quark.docs.amd.com/latest/pytorch/pytorch_example.html>`__ and
`💡ONNX examples <https://quark.docs.amd.com/latest/onnx/onnx_example.html>`__ pages.

Installation
------------

Public Releases from zip or wheel
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Instructions to install Quark from publicly available Python wheels or zip files can be found on our
`🛠️Installation Guide <https://quark.docs.amd.com/latest/install.html>`__

Nightly builds from zip or wheel
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Step 1**: Download and unzip 📥*amd_quark-\*.zip* which has a wheel package in it. You can download wheel package 📥*amd_quark-\*.whl* directly.

   `Artifactory repository <https://xcoartifactory/ui/native/uai-pip-local/com/amd/quark/main/nightly/>`__

   Directory Structure of zip file:

   ::

      + amd_quark-<VERSION>.dev<YYYYMMDD>+<GIT_COMMIT>.zip
         + amd_quark-<VERSION>.dev<YYYYMMDD>+<GIT_COMMIT>-py3-none-any.whl
         + examples    # Examples code of Quark
         + docs        # Off-line documentation of Quark.
         + README.md

   We strongly recommend users download the zip file as it includes examples compatible with the wheel package version.

**Step 2**: Install quark wheel package by

   ::

      pip install amd_quark*.whl

Installation Verification
-------------------------

1. (Optional) Verify the installation by running
   ``python -c "import quark"``. If it does not report error, the installation is done.

2. (Optional) Compile the ``fast quantization kernels``.
   When using Quark's quantization APIs for the first time, it will compile the ``fast quantization kernels`` using your installed Torch and CUDA if available.
   This process may take a few minutes but subsequent quantization calls will be much faster.
   To invoke this compilation now and check if it is successful, run the following command:

   .. code:: bash

      python -c "import quark.torch.kernel"

3. (Optional) Compile the ``custom operators library``.
   When using Quark-ONNX's custom operators for the first time, it will compile the ``custom operators library`` using your local environment.
   To invoke this compilation now and check if it is successful, run the following command:

   .. code:: bash

      python -c "import quark.onnx.operators.custom_ops"

From Source
^^^^^^^^^^^

To install Quark from source for either Windows or Linux, follow the steps below:

**Get Quark Source Code:**

.. code:: bash

   git clone --recursive https://gitenterprise.com/AMDNeuralOpt/Quark
   cd Quark
   # if you are updating an existing checkout
   git submodule sync
   git submodule update --init --recursive

**Install Prerequisites:**

If you are installing from source, you will need:

   * Python 3.9, 3.10, 3.11 or 3.12 is required. Python 3.13 is not supported at the moment.
   * Install PyTorch >= 2.2.0
   * Install ONNX >= 1.16.0
   * Install ONNX Runtime >= 1.17.0, <=1.20.1
   * Install ONNX Runtime Extensions >= 0.4.2

We highly recommend installing an `Anaconda <https://docs.anaconda.com/anaconda/install/>`__  environment.

The `requirements.txt` file contains the necessary dependencies listed for Quark. To install these dependencies, run:

.. code:: bash

   pip install -r requirements.txt

By default, the `requirements.txt` file **does not** contain the *PyTorch* package because it depends on your
Operating System and acceleration hardware (e.g. CPU, CUDA, ROCm, etc).
Follow the steps from the `PyTorch <https://pytorch.org/get-started/locally/>`__ website to install the
appropriate PyTorch package for your system.

**Build and Install Quark:**

Now that you have the prerequisites installed, you can build and install Quark by running:

.. code:: bash

   pip install .

For more information, including installation verification steps,
please refer to the `🛠️Installation Guide <https://quark.docs.amd.com/latest/install.html>`__.

Releases and contributing
-------------------------

Quark is in very active development with several releases a year.
Please let us know if you encounter a bug by `filing an issue <https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/issues>`__.

Any contribution is much appreciated, and the following are some recommendations:

* If you are planning to contribute bug-fixes, please do so without any further discussion.
* If you plan to contribute new features, or extensions to the core, please open an issue and discuss the feature with us first.

To learn more about making a contribution to Quark,
please see our `Contributing <https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/blob/main/CONTRIBUTING.md>`__ page.
For more information about Quark releases, see `Releases <https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/releases>`__ page.

Communication
-------------

* GitHub Issues: Bug reports, feature requests, install issues, RFCs, and any feedback, etc.

* Program Managers, Marketing and internal customers can use our private (internal-only Jira) system to report issues or make requests.

    * Access: If AMD internal users cannot access the `internal JIRA
system <https://jira.xilinx.com/secure/CreateIssue!default.jspa>`__, they should first request access permissions following the instructions provided in
`How to Request Access to JIRA <https://confluence.amd.com/pages/viewpage.action?spaceKey=WTS&title=How+to+Request+Access+to+JIRA>`_.

    * Reporting: Once access is granted, users should file a JIRA ticket under the project named "quark" in the `internal JIRA
system <https://jira.xilinx.com/secure/CreateIssue!default.jspa>`__. to report an issue or make a request.

The Team
--------

Quark is an AMD project led by `Spandan Tiwari <spandan.tiwari@amd.com>`__ and is maintained by several skillful
engineers and researchers contributing to it.
Refer to `CODEOWNERS <https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/blob/main/CODEOWNERS>`__ to identify
the team members responsible for each part of the project.

Resources
---------

- `📖Documentation <https://quark.docs.amd.com>`__: Contains **Getting Started**, **APIs**, **User Guide**, and other detailed information.
- `💡PyTorch Examples <https://quark.docs.amd.com/latest/pytorch/pytorch_examples.html>`__: Examples of Language Model and Image Classification are provided to demonstrate the usage of Quark.
- `💡ONNX Examples <https://quark.docs.amd.com/latest/onnx/onnx_examples.html>`__: Examples of Language Model and Image Classification are provided to demonstrate the usage of Quark.
- `📄FAQ (PyTorch) <https://quark.docs.amd.com/latest/pytorch/pytorch_faq.html>`__: Check out our FAQ for more details.
- `📄FAQ (ONNX) <https://quark.docs.amd.com/latest/onnx/onnx_faq.html>`__: Check out our FAQ for more details.


License
-------

Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
