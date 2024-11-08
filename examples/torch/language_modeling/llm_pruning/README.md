# Language Model Pruning Using Quark

This directory contains examples of pruning of language models (OPT, Llama, etc.) using Quark.

## Preparation

For Llama2 models, download the HF Llama2 checkpoint. The Llama2 models checkpoint can be accessed by submitting a permission request to Meta. For additional details, see the [Llama2 page on Huggingface](https://huggingface.co/docs/transformers/main/en/model_doc/llama2). Upon obtaining permission, download the checkpoint to the `[llama2_checkpoint_folder]`.

Please install the requirements for this example with `pip install -r requirements.txt`.

## Pruning Scripts

You can run the following Python scripts in the `examples/torch/language_modeling/llm_pruning` path. Here we use Llama2-7b as an example.

**Note:**

1. To avoid memory limitations, GPU users can add the `--multi_gpu` argument when running the model on multiple GPUs.
2. CPU users should add the `--device cpu` argument.

### Recipe 1: Evaluation of Llama2 Float16 Model without Pruning

```bash
python3 main.py --model_dir [llama2 checkpoint folder] \
                         --skip_pruning
```

### Recipe 2: Pruning Model and Saved to Safetensors

```bash
python3 main.py --model_dir [llama2 checkpoint folder] \
                         --pruning_algo "osscar" \
                         --num_calib_data 128 \
                         --save_pruned_model \
                         --save_dir save_dir
```

<!--
## License
Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
-->
