# Language Model Quantization Using Quark

This document provides examples of quantizing and exporting the language models(OPT, Llama…) using Quark. [Supported Models](https://quark.docs.amd.com/latest/quark_example_torch_llm_gen.html)

## Preparation

For Llama2 models, download the HF Llama2 checkpoint. The Llama2 models checkpoint can be accessed by submitting a permission request to Meta. For additional details, see the [Llama2 page on Huggingface](https://huggingface.co/docs/transformers/main/en/model_doc/llama2). Upon obtaining permission, download the checkpoint to the `[llama checkpoint folder]`.

For vision-language models such as Llama3.2, please install [VLMEvalKit](https://github.com/open-compass/VLMEvalKit/tree/main) to processe calibration dataset of ScienceQA. To evaluate Llama3.2 on MMMU benchmark, please install the forked repository of [lm-evaluation-harness](https://github.com/linzhao-ai/lm-evaluation-harness).

Please install the requirements for this example with `pip install -r requirements.txt`.

## Quantization & Export Scripts

You can run the following Python scripts in the current path. Here we use Llama as an example.

**Note:**

1. To avoid memory limitations, GPU users can add the `--multi_gpu` argument when running the model on multiple GPUs.
2. CPU users should add the `--device cpu` argument.

### Recipe 1: Evaluation of Llama Float16 Model without Quantization

```bash
python3 quantize_quark.py --model_dir [llama checkpoint folder] \
                         --skip_quantization
```

### Recipe 2: FP8 (OCP fp8_e4m3) Quantization & Json_SafeTensors_Export with KV Cache

```bash
python3 quantize_quark.py --model_dir [llama checkpoint folder] \
                         --output_dir output_dir \
                         --quant_scheme w_fp8_a_fp8 \
                         --kv_cache_dtype fp8 \
                         --num_calib_data 128 \
                         --model_export quark_safetensors
```

### Recipe 3: INT Weight-Only Quantization & Json_SafeTensors_Export with AWQ

```bash
python3 quantize_quark.py --model_dir [llama checkpoint folder] \
                         --output_dir output_dir \
                         --quant_scheme w_int4_per_group_sym \
                         --num_calib_data 128 \
                         --quant_algo awq \
                         --dataset pileval_for_awq_benchmark \
                         --seq_len 512 \
                         --model_export quark_safetensors
```

### Recipe 4: INT Static Quantization & Json_SafeTensors_Export (on CPU)

```bash
python3 quantize_quark.py --model_dir [llama checkpoint folder] \
                         --output_dir output_dir \
                         --quant_scheme w_int8_a_int8_per_tensor_sym \
                         --num_calib_data 128 \
                         --device cpu \
                         --model_export quark_safetensors
```

### Recipe 5: Quantization & GGUF_Export with AWQ (W_uint4 A_float16 per_group asymmetric)

```bash
python3 quantize_quark.py --model_dir [llama checkpoint folder] \
                         --output_dir output_dir \
                         --quant_scheme w_uint4_per_group_asym \
                         --quant_algo awq \
                         --num_calib_data 128 \
                         --group_size 32 \
                         --model_export gguf
```

### Recipe 6: MX Quantization

Quark now supports the datatype microscaling, abbreviated as MX. Use the following command to quantize the model to datatype MX:

```bash
python3 quantize_quark.py --model_dir [llama checkpoint folder] \
                         --output_dir output_dir \
                         --quant_scheme w_mx_fp8 \
                         --num_calib_data 32 \
                         --group_size 32
```

The command above is weight-only quantization. If users want activations to be quantized as well, use the command below:

```bash
python3 quantize_quark.py --model_dir [llama checkpoint folder] \
                         --output_dir output_dir \
                         --quant_scheme w_mx_fp8_a_mx_fp8 \
                         --num_calib_data 32 \
                         --group_size 32
```

### Recipe 7: BFP16 Quantization

Quark now supports the datatype BFP16 (Block Floating Point 16 bits). Use the following command to quantize the model to datatype BFP16:

```bash
python3 quantize_quark.py --model_dir [llama checkpoint folder] \
                         --output_dir output_dir \
                         --quant_scheme w_bfp16 \
                         --num_calib_data 16
```

The command above is weight-only quantization. If users want activations to be quantized as well, use the command below:

```bash
python3 quantize_quark.py --model_dir [llama checkpoint folder] \
                         --output_dir output_dir \
                         --quant_scheme w_bfp16_a_bfp16 \
                         --num_calib_data 16
```

### Recipe 8: MX6 Quantization

Quark now supports the datatype MX6. Use the following command to quantize the model to datatype MX6:

```bash
python3 quantize_quark.py --model_dir [llama checkpoint folder] \
                         --output_dir output_dir \
                         --quant_scheme w_mx6 \
                         --num_calib_data 16
```

The command above is weight-only quantization. If users want activations to be quantized as well, use the command below:

```bash
python3 quantize_quark.py --model_dir [llama checkpoint folder] \
                         --output_dir output_dir \
                         --quant_scheme w_mx6_a_mx6 \
                         --num_calib_data 16
```

**Note:** Exporting quantized MX6 model is not supported yet.

## Tutorial: Running a Model Not on the Supported List

For a new model that is not listed in Quark, you need to modify some relevant files. Follow these steps:

1. **Add the model type to `MODEL_NAME_PATTERN_MAP` in `get_model_type` function in quantize_quark.py.**

   `MODEL_NAME_PATTERN_MAP` describes `model type`, which is used to configure the quant_config for the models.
   You can use part of the model's HF-ID as the key of the dictionary, and the lowercase version of this key as the value.

   ```python
   def get_model_type(model: nn.Module) -> str:
       MODEL_NAME_PATTERN_MAP = {
           "Llama": "llama",
           "OPT": "opt",
           ...
           "Cohere": "cohere",  # <---- Add code HERE
       }
       for k, v in MODEL_NAME_PATTERN_MAP.items():
           if k.lower() in type(model).__name__.lower():
               return v
   ```

2. **Customize `tokenizer` for your model in `get_tokenizer` function in quantize_quark.py.**

   For the most part, the `get_tokenizer` function is applicable. But for some models, such as `CohereForAI/c4ai-command-r-v01`, `use_fast` can only be set to `True` (as of `transformers-4.44.2`).
   You can customize the `tokenizer` by referring to your model's `Model card` on `Hugging Face` and `tokenization_auto.py` in `transformers`.

   ```python
   def get_tokenizer(ckpt_path: str, max_seq_len: int = 2048, model_type: Optional[str] = None) -> AutoTokenizer:
       print(f"Initializing tokenizer from {ckpt_path}")
       use_fast = True if model_type == "grok" or model_type == "cohere" else False
       tokenizer = AutoTokenizer.from_pretrained(ckpt_path,
                                                 model_max_length=max_seq_len,
                                                 padding_side="left",
                                                 trust_remote_code=True,
                                                 use_fast=use_fast)
   ```

3. **[Optional] For some layers you don't want to quantize, add them to `MODEL_NAME_EXCLUDE_LAYERS_MAP` in configuration_preparation.py.**

   If you are quantizing an MoE model, the `gate` layers do not need to be quantized, or there are other layers that you do not want to quantize. You can add `model_type` and `excluding layer name` to `MODEL_NAME_EXCLUDE_LAYERS_MAP`.

   ```python
   MODEL_NAME_EXCLUDE_LAYERS_MAP = {
       "llama": ["lm_head"],
       "opt": ["lm_head"],
       ...
       "cohere": ["lm_head"],  # <---- Add code HERE
   }
   ```

4. **[Optional] If quantizing `kv_cache`, add the names of kv layers to `MODEL_NAME_KV_LAYERS_MAP` in configuration_preparation.py.**

   When quantizing `kv_cache`, add `model_type` and `kv layers name` to `MODEL_NAME_KV_LAYERS_MAP`.

   ```python
   MODEL_NAME_KV_LAYERS_MAP = {
       "llama": ["*k_proj", "*v_proj"],
       "opt": ["*k_proj", "*v_proj"],
       ...
       "cohere": ["*k_proj", "*v_proj"],  # <---- Add code HERE
   }
   ```

5. **[Optional] If using GPTQ, SmoothQuant, and AWQ, add `awq_config.json` and `gptq_config.json` for the model.**

   Quark relies on `awq_config.json` and `gptq_config.json` to execute GPTQ, SmoothQuant, and AWQ.

   Create a model directory named after the `model_type` under `Quark/examples/torch/language_modeling/models` and create `awq_config.json` and `gptq_config.json` in this directory.

   - **For GPTQ:**

     The config file should be named `gptq_config.json`. You should collate all linear layers in decoder layers and put them in the `inside_layer_modules` list and put the decoder layers name in the `model_decoder_layers` list.

   - **For SmoothQuant and AWQ:**

     SmoothQuant and AWQ use the same file named `awq_config.json`. In general, for each decoder layer, you need to process four parts (`linear_qkv`, `linear_o`, `linear_mlp_fc1`, `linear_mlp_fc2`). You can refer to existing configurations for guidance.

## Tutorial: Generating AWQ Configuration Automatically (Experimental)

We provide a script `awq_auto_config_helper.py` to simplify user operations by quickly identifying modules compatible with the "AWQ" and "SmoothQuant" algorithms within the model through torch.compile.

### Installation

This script requires PyTorch version 2.4 or higher.

### Usage

The `MODEL_DIR` variable should be set to the model name from Hugging Face, such as `facebook/opt-125m`, `Qwen/Qwen2-0.5B`, or `EleutherAI/gpt-j-6b`.

To run the script, use the following command:

```bash
MODEL_DIR="your_model"
python awq_auto_config_helper.py --model_dir "${MODEL_DIR}"
```

<!--
## License
Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
-->
