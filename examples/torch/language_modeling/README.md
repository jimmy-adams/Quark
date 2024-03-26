#  Llama2 FP8 Quantization using Quark

This document provides examples of quantizing and exporting the Llama2 models with an FP8(e4m3fn) format and a scaled FP8 KV cache using Quark.
  
## Preparation

1. Install Anaconda by following this [guide](https://www.anaconda.com/). Then create and activate a conda enviroment using the command below:
```
    conda create -n quark python=3.9
    conda activate quark
```

2. Install Quark using the command below in the current directory:
```
    pip install quark-0.1.0-py3-none-any.whl
```

3. Install available pytorch that is compatible with the environment:
```
    pip install torch==2.2
```

4. Download the HF Llama2 checkpoint. The Llama2 models checkpoint can be accessed by submitting a permission request to Meta. For additional details, see the [Llama2 page on Huggingface](https://huggingface.co/docs/transformers/main/en/model_doc/llama2). Upon obtaining permission, download the checkpoint to the `[llama2_checkpoint_folder]`

## Quantization & Export

Run following python script in current path for quantizing and exporting:

    python3 quantize_quark.py --model_dir [llama2 checkpoint folder] --output_dir [output_dir] --kv_cache_dtype fp8 --calib_size 512 --do_quantize True --do_eval True --do_export True

If the code runs successfully, it will produce one JSON file and one .safetensor file in `[output_dir]` and the terminal will display `[Quark] Quantized model exported to ... successfully.`
