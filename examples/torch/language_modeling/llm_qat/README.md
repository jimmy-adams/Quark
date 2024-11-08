# Language Model QAT Using Quark

This document provides examples of Quantization-Aware Training (QAT) for language models using Quark.

## Preparation

(Optional) For LLM models, download the Huggingface checkpoint.

Please install the requirements for this example with `pip install -r requirements.txt`.

## QAT Scripts

You can run the following Python scripts in the `examples/torch/language_modeling/llm_qat` path. Here we use Phi-3-mini as an example.

**Note:**

1. For Full Fine-Tuning of Large Language Models, please choose Fine-Tuning Data carefully

### Recipe 1: Evaluation of LLM Model

```bash
    mkdir Chatglm3-6B
    CUDA_VISIBLE_DEVICES=0 python main.py \
                         --model THUDM/chatglm3-6b \
                         --model_trust_remote_code \
                         --output_dir Chatglm3-6B \
                         --skip_quantization \
                         --skip_finetune \
                         --eval_task wikitext | tee Chatglm3-6B/test_bf16.log
```

### Recipe 2: QAT Model (E2E Full Fine-Tune)

```bash
    CUDA_VISIBLE_DEVICES=0,1,2,3 python main.py \
                         --model THUDM/chatglm3-6b \
                         --model_trust_remote_code \
                         --output_dir Chatglm3-6B \
                         --quant_scheme w_uint4_g128_asym \
                         --finetune_dataset wikitext \
                         --finetune_datasubset wikitext-2-raw-v1 \
                         --finetune_epoch 10 \
                         --finetune_lr 2e-5 \
                         --finetune_iter 500 \
                         --finetune_seqlen 512 \
                         --finetune_batchsize 8 \
                         --skip_evaluation | tee Chatglm3-6B/finetune_w_uint4_g128_asym.log

```

### Recipe 3: Do Evaluation after QAT

```bash
    CUDA_VISIBLE_DEVICES=0 python main.py \
                         --model THUDM/chatglm3-6b \
                         --model_trust_remote_code \
                         --output_dir Chatglm3-6B \
                         --quant_scheme w_uint4_g128_asym \
                         --quant_resume \
                         --skip_finetune \
                         --eval_task wikitext | tee Chatglm3-6B/test_w_uint4_g128_asym_finetuned.log

```

<!--
## License
Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
-->
