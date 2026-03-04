..
    Copyright (c) 2024 Advanced Micro Devices, Inc.

LoRA
====

LoRA refers to Low Rank Adapter.

Given an ONNX model, and an LoRA adapter:

1. We can apply the LoRA adapter to the model.
2. The lora application happened on each targeted matmul projection.
3. The LoRA formula is `W_{new} = W + \\scaling_factor \\cdot (A \\cdot B)`


This tool preprocesses LoRA adapter files for use with our NPU-compatible LLM models.
It converts LoRA weights from SafeTensors format to binary format with BFP16
quantization and specific tensor layouts optimized for hardware acceleration.

Key Features:
- Loads LoRA adapters from SafeTensors files
- Converts weights to BFP16 format for efficient inference
- Reshapes tensors for optimized memory layouts
- Generates header and binary files for runtime loading
- Supports verification of written files
- Performs QKV fusion plus SVD-based delta matrix factorization
- Pads lower-rank matrices to target rank for consistency

Usage
-----

Lora Processing requires:

1. *lora-file* - Path to lora adapter
2. *mode* - Processing mode: ``prefill_eager``, ``prefill_fusion`` (default), or ``token``

   - ``prefill_eager`` - For models using NPU eager prefill. Requires *base-model-header* to read operator names (MatMulNBits, SSMLP, GQO) from the base model header.
   - ``prefill_fusion`` - For models using NPU fusion prefill. Uses LoRA adapter tensor names directly (e.g. ``q_proj_lora.0``) with V2 data format.
   - ``token`` - For token phase processing. Uses LoRA adapter tensor names directly with flat data format.

Optional:

1. *base-model-header* - Base model header file to use for lora adapter (required for ``prefill_eager`` mode)
2. *scaling-factor* - Scaling factor of lora weights, default is 1.0
3. *output-dir* - Directory to save output files, default is the "current_directory/lora_bin".
4. *lora-name* - Name of the target lora adapter, default is "lora".
5. *verify* - Verify the written files with original data, default is False.
6. *verbose* - Enable verbose output for debugging, default is False.


See the :ref:`command-line arguments <cli:lora-process>` for the full list of arguments and options.

Examples
--------

For fusion models (prefill_fusion + token):

.. code-block:: console

    onnx_utils lora-process --lora-file adapter_model.safetensors --lora-name gsm8k --scaling-factor 0.25 --mode prefill_fusion
    onnx_utils lora-process --lora-file adapter_model.safetensors --lora-name gsm8k --scaling-factor 0.25 --mode token

For eager prefill models (prefill_eager + token):

.. code-block:: console

    onnx_utils lora-process --lora-file adapter_model.safetensors --lora-name gsm8k --base-model-header /path/to/model.pb.bin --scaling-factor 0.25 --mode prefill_eager
    onnx_utils lora-process --lora-file adapter_model.safetensors --lora-name gsm8k --scaling-factor 0.25 --mode token

The output files will be saved in the current directory under ``lora_bin`` as ``gsm8k_prefill.pb.bin``, ``gsm8k_prefill.bin``, ``gsm8k_token.pb.bin``, and ``gsm8k_token.bin``.
