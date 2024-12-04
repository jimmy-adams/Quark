# Language Model Evaluation in Quark

This document provides comprehensive guidelines for evaluating large language models (LLMs) and multimodal models. The evaluation process supports both pre-trained (unquantized) and Quark quantized models, and evaluation metrics includes perplexity (PPL) on WikiText2 and accuracy on various [benchmark tasks](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks). This guide uses the llm_eval.py script as an example for model evaluation.

## Quick Start

Please install the requirements for this example:

```bash
pip install -r requirements.txt
```

Notes:

- Perplexity evaluation is enabled via the --ppl flag.
- Task evaluation requires adding new tasks to the evaluation list.

### 1. Evaluate pre-trained model

This example demonstrates evaluating a pretrained model without quantization on perplexity and OpenLLM tasks.

#### Evaluate LLMs using single gpu: ppl and openllm

```bash
python llm_eval.py \
    --model hf \
    --model_args pretrained=[llm checkpoint] \
    --tasks openllm \
    --ppl \
    --trust_remote_code \
    --batch_size 1 \
    --device cuda
```

#### Evaluate multimodal models using multi_gpus: ppl and mmmu_val

```bash
python llm_eval.py \
    --model hf-multimodal \
    --model_args pretrained=[multimodal model checkpoint] \
    --tasks mmmu_val \
    --ppl \
    --trust_remote_code \
    --batch_size 1 \
    --multi_gpu \
    --device cuda
```

### 2. Evaluate Quantized Model Exported by Quark

This example demonstrates evaluating a Quark quantized model on both perplexity and OpenLLM tasks.

#### Evaluate LLMs using single gpu: ppl and openllm

```bash
python llm_eval.py \
    --model hf \
    --model_args pretrained=[llm checkpoint] \
    --model_reload \
    --import_file_format hf_format \
    --import_model_dir [quantized_model_dir] \
    --tasks openllm \
    --ppl \
    --trust_remote_code \
    --batch_size 1 \
    --device cuda
```

#### Evaluate multimodal models using multi_gpus: ppl and mmmu_val

```bash
python llm_eval.py \
    --model hf-multimodal \
    --model_args pretrained=[multimodal model checkpoint] \
    --model_reload \
    --import_file_format hf_format \
    --import_model_dir [quantized_model_dir] \
    --tasks mmmu_val \
    --ppl \
    --trust_remote_code \
    --batch_size 1 \
    --multi_gpu \
    --device cuda
```

<!--
## License
Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
-->
