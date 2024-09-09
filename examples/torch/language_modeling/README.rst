Language Model Quantization using Quark
=======================================

This document provides examples of quantizing and exporting the language models(OPT, Llama…) using Quark. We offer several scripts for various quantization strategies. If users wish to apply their own **Customer Settings** for the ``calibration method``, ``dataset``, or ``quant config``, they can refer to the Quark's User Guide for help.

Models supported
----------------

+--------------+-------------------------+---------+---------+--------------------+-------------------------------------+---------+-------------+------------------------+------------------+
| Model Family | Model Name              |  FP16   | BFP16   | FP8(+FP8_KV_CACHE) | W_UIN4(Per group)+A_BF16(+AWQ/GPTQ) | INT8    | SmoothQuant | FP8 SafeTensors Export | INT8 ONNX Export |
+==============+=========================+=========+=========+====================+=====================================+=========+=============+========================+==================+
| LLAMA 2      | meta-llama/Llama-2-*-hf |  ✓      | ✓       | ✓                  | ✓                                   | ✓       | ✓           | ✓                      | ✓                |
+--------------+-------------------------+---------+---------+--------------------+-------------------------------------+---------+-------------+------------------------+------------------+
| LLAMA 3      | meta-llama/Llama-3-*-hf |  ✓      | ✓       | ✓                  | ✓                                   | ✓       | ✓           | ✓                      | ✓                |
+--------------+-------------------------+---------+---------+--------------------+-------------------------------------+---------+-------------+------------------------+------------------+
| OPT          | facebook/opt-*          |  ✓      | ✓       | ✓                  | ✓                                   | ✓       | ✓           | ✗                      | ✓                |
+--------------+-------------------------+---------+---------+--------------------+-------------------------------------+---------+-------------+------------------------+------------------+
| Qwen 1.5     | Qwen/Qwen1.5-*          |  ✓      | ✓       | ✓                  | ✓                                   | ✓       | ✓           | ✗                      | ✓                |
+--------------+-------------------------+---------+---------+--------------------+-------------------------------------+---------+-------------+------------------------+------------------+


Note: ``*`` represents different model sizes, such as ``7b``.

Preparation
-----------

For Llama2 models, download the HF Llama2 checkpoint. The Llama2 models checkpoint can be accessed by submitting a permission request to Meta.
For additional details, see the `Llama2 page on Huggingface <https://huggingface.co/docs/transformers/main/en/model_doc/llama2>`__. Upon obtaining permission, download the checkpoint to the ``[llama2_checkpoint_folder]``.

Quantization & Export Scripts
-----------------------------

You can run the following python scripts in the ``examples/torch/language_modeling`` path. Here we use Llama2-7b as an example.

**Recipe 1: Evaluation of Llama2 float16 model without quantization**

::

   python3 quantize_quark.py --model_dir [llama2 checkpoint folder] \
                             --skip_quantization

**Recipe 2: Quantization & Json_SafeTensors_Export of Llama2 with AWQ (W_uint4 A_float16 per_group asymmetric)**

::

   python3 quantize_quark.py --model_dir [llama2 checkpoint folder] \
                             --output_dir output_dir \
                             --quant_scheme w_uint4_per_group_asym \
                             --num_calib_data 128 \
                             --quant_algo awq \
                             --dataset pileval_for_awq_benchmark \
                             --seq_len 512 \
                             --model_export quark_safetensors

If the code runs successfully, it will produce one JSON file and one .safetensor file in ``[output_dir]`` and the terminal will display ``[Quark] Json-safetensors quantized model exported to ... successfully.``

**Recipe 3: Quantization & Json_SafeTensors_Export of Llama2 with W_int4 A_float16 per_group symmetric**

::

   python3 quantize_quark.py --model_dir [llama2 checkpoint folder] \
                             --output_dir output_dir \
                             --quant_scheme w_int4_per_group_sym \
                             --num_calib_data 128 \
                             --model_export quark_safetensors

If the code runs successfully, it will produce one JSON file and one .safetensor file in ``[output_dir]`` and the terminal will display ``[Quark] Json-safetensors quantized model exported to ... successfully.``

**Recipe 4: Quantization & Json_SafeTensors_Export of W_FP8_A_FP8 with FP8 KV cache**

::

   python3 quantize_quark.py --model_dir [llama2 checkpoint folder] \
                             --output_dir output_dir \
                             --quant_scheme w_fp8_a_fp8 \
                             --kv_cache_dtype fp8 \
                             --num_calib_data 128 \
                             --model_export quark_safetensors

If the code runs successfully, it will produce one JSON file and one .safetensor file in ``[output_dir]`` and the terminal will display ``[Quark] Json-safetensors quantized model exported to ... successfully.``

**Recipe 5: Quantization & Json_SafeTensors_Export of only W_FP8_A_FP8**

::

   python3 quantize_quark.py --model_dir [llama2 checkpoint folder] \
                             --output_dir output_dir \
                             --quant_scheme w_fp8_a_fp8 \
                             --num_calib_data 128 \
                             --model_export quark_safetensors

If the code runs successfully, it will produce one JSON file and one .safetensor file in ``[output_dir]`` and the terminal will display ``[Quark] Json-safetensors quantized model exported to ... successfully.``

**Recipe 6: Quantization & Json_SafeTensors_Export of W_FP8_A_FP8_O_FP8**

::

   python3 quantize_quark.py --model_dir [llama2 checkpoint folder] \
                             --output_dir output_dir \
                             --quant_scheme w_fp8_a_fp8_o_fp8 \
                             --num_calib_data 128 \
                             --model_export quark_safetensors

If the code runs successfully, it will produce one JSON file and one .safetensor file in ``[output_dir]`` and the terminal will display ``[Quark] Json-safetensors quantized model exported to ... successfully.``

**Recipe 7: Quantization & Json_SafeTensors_Export of W_FP8_A_FP8_O_FP8 without weight scaling factors merged.** And if option
"-no_weight_matrix_merge" is not set, weight scaling factors of are merged.

::

   python3 quantize_quark.py --model_dir [llama2 checkpoint folder] \
                             --output_dir output_dir \
                             --quant_scheme w_fp8_a_fp8_o_fp8 \
                             --num_calib_data 128 \
                             --model_export quark_safetensors \
                             --no_weight_matrix_merge

If the code runs successfully, it will produce one JSON file and one .safetensor file in ``[output_dir]`` and the terminal will display ``[Quark] Quantized model exported to ... successfully.``

**Recipe 8: Quantization & vLLM_Adopt_SafeTensors_Export of
W_FP8_A_FP8_O_FP8**

::

   python3 quantize_quark.py --model_dir [llama2 checkpoint folder] \
                             --output_dir output_dir \
                             --quant_scheme w_fp8_a_fp8_o_fp8 \
                             --num_calib_data 128 \
                             --model_export vllm_adopted_safetensors

If the code runs successfully, it will produce one JSON file and one .safetensor file in ``[output_dir]`` and the terminal will display ``[Quark] VLLM adopted quantized model exported to ... successfully.``

**Recipe 9: Quantization & Torch compile of W_INT8_A_INT8_PER_TENSOR_SYM**

::

   python3 quantize_quark.py --model_dir [llama2 checkpoint folder] \
                             --output_dir output_dir \
                             --quant_scheme w_int8_a_int8_per_tensor_sym \
                             --num_calib_data 128 \
                             --device cpu \
                             --data_type bfloat16 \
                             --model_export torch_compile

**Recipe 10: Quantization & GGUF_Export with AWQ (W_uint4 A_float16 per_group asymmetric)**

::

   python3 quantize_quark.py --model_dir [llama2 checkpoint folder] \
                             --output_dir output_dir \
                             --quant_scheme w_uint4_per_group_asym \
                             --quant_algo awq \
                             --num_calib_data 128 \
                             --group_size 32 \
                             --model_export gguf

If the code runs successfully, it will produce one gguf file in ``[output_dir]`` and the terminal will display ``GGUF quantized model exported to ... successfully.``

**Recipe 11: MX Quantization**

Quark now supports the datatype microscaling which is abbreviated as MX. Use the following command to quantize model to datatype MX:

::

   python3 quantize_quark.py --model_dir [llama2 checkpoint folder] \
                             --output_dir output_dir \
                             --quant_scheme w_mx_fp8 \
                             --num_calib_data 32 \
                             --group_size 32

The command above is weight-only quantization. If users want activations to be quantized as well, use the command below:

::

   python3 quantize_quark.py --model_dir [llama2 checkpoint folder] \
                             --output_dir output_dir \
                             --quant_scheme w_mx_fp8_a_mx_fp8 \
                             --num_calib_data 32 \
                             --group_size 32

**Recipe 12: BFP16 Quantization**

Quark now supports the datatype BFP16 which is short for block floating point 16 bits. Use the following command to quantize model to datatype BFP16:

::

   python3 quantize_quark.py --model_dir [llama2 checkpoint folder] \
                             --output_dir output_dir \
                             --quant_scheme w_bfp16 \
                             --num_calib_data 16

The command above is weight-only quantization. If users want activations to be quantized as well, use the command below:

::

   python3 quantize_quark.py --model_dir [llama2 checkpoint folder] \
                             --output_dir output_dir \
                             --quant_scheme w_bfp16_a_bfp16 \
                             --num_calib_data 16


Running a New Model
-------------------

For a new model that is not listed in Quark, you need to modify some relevant files.
There are several steps to follow.

-  Step 1: add the model type to ``MODEL_NAME_PATTERN_MAP`` in ``get_model_type`` function in quantize_quark.py.
-  Step 2: [Optional] customize ``tokenizer`` for your model in ``get_tokenizer`` function in quantize_quark.py
-  Step 3: [Optional] for some layers you don't want to quantize, add them to ``EXCLUDE_LAYERS`` in configuration_preparation.py.
-  Step 4: [Optional] add ``*_config.json`` for model, if using GPTQ, SmoothQuant and AWQ.


Step 1: Add the model type to ``MODEL_NAME_PATTERN_MAP`` in ``get_model_type`` function in quantize_quark.py.
_____________________________________________________________________________________________________________
``MODEL_NAME_PATTERN_MAP`` describes model type, which is used to configure the quant_config for the models.
You can use the part of the model's HF-ID as the key of the dictionary, and the lowercase version of this key as the value.
For ``CohereForAI/c4ai-command-r-v01``, you can add ``{"Cohere": "cohere"}`` to ``MODEL_NAME_PATTERN_MAP``.

.. code:: python

    def get_model_type(model: nn.Module) -> str:
        MODEL_NAME_PATTERN_MAP = {
            "Llama": "llama",
            "OPT": "opt",
            "Qwen2Moe": "qwen2moe",
            "QWen2": "qwen2",
            "QWen": "qwen",
            "ChatGLM": "chatglm",
            "Phi3": "phi3",
            "Phi": "phi",
            "Mistral": "mistral",
            "GPTJ": "gptj",
        }
        for k, v in MODEL_NAME_PATTERN_MAP.items():
            if k.lower() in type(model).__name__.lower():
                return v

Step 2: [Optional] Customize ``tokenizer`` for your model in ``get_tokenizer`` function in quantize_quark.py.
_____________________________________________________________________________________________________________
For the most part, ``get_tokenizer`` function is applicable. But for some models, such as ``CohereForAI/c4ai-command-r-v01``, ``use_fast`` can only be set to ``True`` (as of ``transformers-4.44.2``).
You can customize the ``tokenizer`` by referring to your model's ``Model card`` on ``Hugging Face`` and tokenization_auto.py in ``transformers``.

.. code:: python

    def get_tokenizer(ckpt_path: str, max_seq_len: int = 2048, model_type: Optional[str] = None) -> AutoTokenizer:
    print(f"Initializing tokenizer from {ckpt_path}")
    tokenizer = AutoTokenizer.from_pretrained(ckpt_path,
                                              model_max_length=max_seq_len,
                                              padding_side="left",
                                              trust_remote_code=True,
                                              use_fast=False)

Step 3: [Optional] For some layers you don't want to quantize, add them to ``EXCLUDE_LAYERS`` in configuration_preparation.py.
______________________________________________________________________________________________________________________________
Normally, if you are quantizing a MoE model, the ``gate`` layers do not need to be quantized, or there are other layers that you do not want to quantize, you can add their name to ``EXCLUDE_LAYERS``.
You can add the name of the layer or part of the name with wildcards.

.. code:: python

    EXCLUDE_LAYERS = ["lm_head", "*.gate", "*.shared_expert_gate"]
    quant_config = replace(quant_config, exclude=EXCLUDE_LAYERS)

Step 4: [Optional] Add ``*_config.json`` for model, if using GPTQ, SmoothQuant and AWQ.
_______________________________________________________________________________________

Quark relies on ``*_config.json`` to execute GPTQ, SmoothQuant and AWQ.
Therefore, you must create a model directory named after the ``model_type`` mentioned in Step1 under ``Quark/examples/torch/language_modeling/models`` and create ``*_config.json`` in this directory.
Take the ``meta-llama/Llama-2-7b`` model as an example, we create directory named ``llama`` in ``Quark/examples/torch/language_modeling/models``.

For GPTQ
++++++++

The config file should be named by ``gptq_config.json``. You should collate all linear layers in decoder layers, and put them in ``inside_layer_modules`` list, and put the decoder layers name in ``model_decoder_layers`` list, like this

.. code:: python

    {
    "inside_layer_modules": ["self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj", "self_attn.o_proj", "mlp.up_proj", "mlp.gate_proj", "mlp.down_proj"],
    "model_decoder_layers": "model.layers"
    }

For SmoothQuant and AWQ
+++++++++++++++++++++++

SmoothQuant and AWQ use same file named ``awq_config.json``.
In general, for each decoder layer, you need to process four parts (linear_qkv, linear_o, linear_mlp_fc1, linear_mlp_fc2).
You should provide them with the previous adjacent layer (``prev_op``), input layer (``inp``), inspecting layer (``module2inspect``).
If there is a necessary condition to inspect, you can use ``condition`` to check, ``help`` is optional and can provide additional information.
Additionally, when you quantize a model with GQA, ``num_attention_heads`` and ``num_key_value_heads`` should be added to ``awq_config.json``, and ``alpha`` should be specified specifically as ``0.85``, which influences how aggressively weights are quantized.
At last, put the decoder layers name in ``model_decoder_layers``.
You can refer to ``awq_config.json`` of ``llama`` and ``qwen2_7b``, like this:

.. code:: python

    # llama2-7b
    {
    "scaling_layers":[
    {
    "prev_op": "input_layernorm",
    "layers": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
    "inp": "self_attn.q_proj",
    "module2inspect": "self_attn"
    },
    {
    "prev_op": "self_attn.v_proj",
    "layers": ["self_attn.o_proj"],
    "inp": "self_attn.o_proj",
    "help": "attention out, Please refer to https://github.com/mit-han-lab/llm-awq/pull/67#issue-1850622696, if module.self_attn.v_proj.weight.shape == module.self_attn.o_proj.weight.shape",
    "condition": "module.self_attn.v_proj.weight.shape == module.self_attn.o_proj.weight.shape"
    },
    {
    "prev_op": "post_attention_layernorm",
    "layers": ["mlp.gate_proj", "mlp.up_proj"],
    "inp": "mlp.gate_proj",
    "module2inspect": "mlp"
    },
    {
    "prev_op": "mlp.up_proj",
    "layers": ["mlp.down_proj"],
    "inp": "mlp.down_proj"
    }
    ],
    "model_decoder_layers": "model.layers"
    }

    #qwen2_7b
    {
    "scaling_layers":[
    {
    "prev_op": "input_layernorm",
    "layers": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
    "inp": "self_attn.q_proj",
    "module2inspect": "self_attn"
    },
    {
    "prev_op": "self_attn.v_proj",
    "layers": ["self_attn.o_proj"],
    "inp": "self_attn.o_proj"
    },
    {
    "prev_op": "post_attention_layernorm",
    "layers": ["mlp.gate_proj", "mlp.up_proj"],
    "inp": "mlp.gate_proj",
    "module2inspect": "mlp"
    },
    {
    "prev_op": "mlp.up_proj",
    "layers": ["mlp.down_proj"],
    "inp": "mlp.down_proj"
    }
    ],
    "model_decoder_layers": "model.layers",
    "num_attention_heads": 28,
    "num_key_value_heads": 4,
    "alpha": 0.85
    }


If you need to quantize a MoE model, the configuration for the ``mlp`` layers is different. You can refer to ``Quark/examples/torch/language_modeling/models/qwen2moe/awq_config.json`` for guidance.


AWQ Automatic Configuration
---------------------------

We provide a script `awq_auto_config_helper.py` to simplify user operations by quickly identifying modules compatible with the "AWQ" and "SmoothQuant" algorithms within the model through torch.compile.

Installation
____________

This script requires PyTorch version 2.4 or higher.

Usage
_____

The `MODEL_DIR` variable should be set to the model name from Hugging Face, such as `facebook/opt-125m`, `Qwen/Qwen2-0.5B`, or `EleutherAI/gpt-j-6b`.

To run the script, use the following command::

    MODEL_DIR="your_model"
    python awq_auto_config_helper.py --model_dir "${MODEL_DIR}"

.. raw:: html

   <!--
   ## License
   Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
   -->
