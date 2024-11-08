# Language Model Evaluation in Quark

This document provides examples of evaluating large language models using Quark evaluation API. Models are evaluated either by calculating perplexity (PPL) on WikiText2 or [benchmark tasks](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks). The evaluated models can be either pre-trained or quantized, and evaluation can be performed after the model is exported from Quark or during the quantization pipeline. Here, we use PTQ method for evaluation as an example. For QAT or pruning, the evaluation APIs can be employed in a similar way.

## Quick Start

Please install the requirements for this example:

```bash
pip install -r requirements.txt
```

Note that perplexity evaluation is performed by default in the PTQ pipeline. For task evaluation, you only need to add new tasks to the evaluation list as follows.

### Evaluate Pre-trained Model without Quantization: PPL and openllm

```bash
cd ../llm_ptq
python3 quantize_quark.py --model_dir [model checkpoint] \
                          --skip_quantization \
                          --tasks openllm
```

### Evaluate Quantized Model during PTQ Pipeline: PPL and MMLU

```bash
python3 quantize_quark.py --model_dir [model checkpoint] \
                          --output_dir output_dir \
                          --quant_scheme w_fp8_a_fp8 \
                          --kv_cache_dtype fp8 \
                          --num_calib_data 128 \
                          --tasks mmlu \
                          --eval_batch_size 8 \
                          --model_export quark_safetensors
```

### Evaluate Quantized Model Exported by Quark: PPL and arc_challenge, hellaswag

```bash
python3 quantize_quark.py --model_dir [model checkpoint] \
                          --safetensors_model_reload \
                          --safetensors_model_dir [output_dir] \
                          --tasks arc_challenge,hellaswag
```

<!--
## License
Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
-->
