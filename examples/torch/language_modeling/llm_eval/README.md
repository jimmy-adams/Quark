# Language Model Evaluation in Quark

This document provides comprehensive guidelines for evaluating large language models (LLMs) via the command line. The evaluation process supports both pre-trained and quantized models, and includes tasks such as perplexity (PPL) measurement on WikiText2 and evaluations on various [benchmark tasks](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks). Models can be evaluated after being exported from Quark or directly in bf16 (bfloat16) format. This guide uses the llm_eval.py script as an example for model evaluation.

## Quick Start

Please install the requirements for this example:

```bash
pip install -r requirements.txt
```

Notes:

- Perplexity evaluation is enabled via the --ppl flag.
- Task evaluation requires adding new tasks to the evaluation list.

### 1. Evaluate pre-trained model: PPL and openllm tasks

This example demonstrates evaluating a pretrained model for both PPL and OpenLLM tasks.

```bash
python llm_eval.py \
    --model hf \
    --model_args pretrained=[model checkpoint] \
    --tasks openllm \
    --ppl \
    --trust_remote_code \
    --batch_size 1 \
    --device cuda \
```

### 2. Evaluate Quantized Model Exported by Quark: PPL and openllm tasks

This example demonstrates evaluating a quantized model  for both PPL and OpenLLM tasks.

```bash
python llm_eval.py \
    --model hf \
    --model_args pretrained=[model checkpoint] \
    --tasks openllm \
    --ppl \
    --trust_remote_code \
    --safetensors_model_dir [output_dir] \
    --batch_size 1 \
    --multi_gpu \
    --device cuda \
```

<!--
## License
Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
-->
