#  Language Model Quantization using Quark

This document provides examples of quantizing and exporting the language models(OPT, Llama...) using Quark.

## Models supported

The following models are supported with 4 recipies

| Model Name                   |   AWQ   |  GPTQ   | GPTQSmoothQuant | KV cache FP8(e4m3fn) | SafeTensors Export | 
|------------------------------|---------|---------|-----------------|----------------------|--------------------|
| facebook/opt*                | &check; | &check; |     &check;     |        &check;       |       &times;      |
| llama-2-7b                   | &check; | &check; |     &check;     |        &check;       |       &check;      |
| llama-2-13b                  | &check; | &check; |     &check;     |        &check;       |       &check;      |

## Preparation

1. Install Anaconda by following this [guide](https://www.anaconda.com/). Then create and activate a conda enviroment using the command below:
```
    conda create -n quark python=3.9
    conda activate quark
```

2. Install Quark refering this [guild](./../../../README.md#installation).


3. For Llama2 models, download the HF Llama2 checkpoint. The Llama2 models checkpoint can be accessed by submitting a permission request to Meta. For additional details, see the [Llama2 page on Huggingface](https://huggingface.co/docs/transformers/main/en/model_doc/llama2). Upon obtaining permission, download the checkpoint to the `[llama2_checkpoint_folder]`

## Quantization & Export Scripts

There are 4 evaluation/quantization recipes. You can run the following python scripts in current path.

### Recipe 1: Evaluation of Llama2 float16 model without quantization

    python3 quantize_quark.py --model_dir [llama2 checkpoint folder] \
                              --calib_size 128 \
                              --skip_quantization

Llama2-7b perplexity with wikitext dataset: 5.4720

### Recipe 2: Quantization & SafeTensors_Export of Llama2 with AWQ (w_int4 a_float16 per_group)

    python3 quantize_quark.py --model_dir [llama2 checkpoint folder] \
                              --output_dir [output_dir] \
                              --w_dtype int4 \
                              --calib_size 128 \
                              --qscheme per_group \
                              --group_size 128 \
                              --export_safetensors True \
                              --quant_algo awq \
                              --dataset pileval \
                              --seq_len 512

If the code runs successfully, it will produce one JSON file and one .safetensor file in `[output_dir]` and the terminal will display `[Quark] Quantized model exported to ... successfully.`
Llama2-7b perplexity with wikitext dataset: 5.6166

### Recipe 3: Quantization & SafeTensors_Export of Llama2 W_FP8_A_FP8 with FP8 KV cache

    python3 quantize_quark.py --model_dir [llama2 checkpoint folder] \
                            --output_dir [output_dir] \
                            --kv_cache_dtype fp8 \
                            --calib_size 512 \
                            --export_safetensors True \
                            --skip_evaluation

If the code runs successfully, it will produce one JSON file and one .safetensor file in `[output_dir]` and the terminal will display `[Quark] Quantized model exported to ... successfully.`
