#  Language Model Quantization using Quark

This document provides examples of quantizing and exporting the language models with an FP8(e4m3fn) format and a scaled FP8 KV cache using Quark.

## Models supported

The following models are supported with 4 recipies

| Model Name                   | SmoothQuant |   AWQ   |   GPTQ  | FP8 KV cache |
|------------------------------|-------------|---------|---------|--------------|
| facebook/opt-125m            |             |         |         |              |
| facebook/opt-1.3b            |             |         |         |              |
| facebook/opt-2.7b            |             |         |         |              |
| facebook/opt-6.7b            |             |         |         |              |
| facebook/opt-13b             |             |         |         |              |
| llama-2-7b*                  |  &check;    | &check; |         |   &check;    |
| llama-2-13b*                 |  &check;    | &check; |         |   &check;    |

## Preparation

1. Install Anaconda by following this [guide](https://www.anaconda.com/). Then create and activate a conda enviroment using the command below:
```
    conda create -n quark python=3.9
    conda activate quark
```

2. Install Quark refering this [guild](./../../../README.md#installation)


3. For Llama2 models, download the HF Llama2 checkpoint. The Llama2 models checkpoint can be accessed by submitting a permission request to Meta. For additional details, see the [Llama2 page on Huggingface](https://huggingface.co/docs/transformers/main/en/model_doc/llama2). Upon obtaining permission, download the checkpoint to the `[llama2_checkpoint_folder]`

## Quantization & Export Scripts

Run following python scripts in current path:

### Evaluation of Llama2 float16 model without quantization

### Quantization of Llama2 with AWQ (w_int4 a_float16 per_group)

### Quantization of Llama2 with Smoothquant (w_int4 a_float16 )

### Quantization of Llama2 with GPTQ (w_int4 )

### Quantization of Llama2 & ONNX_Export (W_Int8)

### Quantization & NPZ_Export of Llama2 W_FP8_A_FP8 with FP8 KV cache

    python3 quantize_quark.py --model_dir [llama2 checkpoint folder] --output_dir [output_dir] --kv_cache_dtype fp8 --calib_size 512 --do_quantize True --do_eval True --do_export True

If the code runs successfully, it will produce one JSON file and one .safetensor file in `[output_dir]` and the terminal will display `[Quark] Quantized model exported to ... successfully.`
