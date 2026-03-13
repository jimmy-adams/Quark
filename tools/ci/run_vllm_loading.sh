#!/bin/bash

set -e
set -o pipefail
set -x

if [ $# -eq 0 ]; then
    echo "Error: workspace_root_dir parameter is required"
    echo "Usage: $0 <workspace_root_dir>"
    exit 1
fi

workspace_root_dir=$1
echo "Running VLLM loading tests..."
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

# Test 1: Load model with weight FP8 and activation FP8
echo "Test 1: Loading model with weight FP8 and activation FP8"
python3 -c "import vllm;from vllm import LLM;model = LLM(model='${workspace_root_dir}/examples/torch/language_modeling/llm_ptq/w_fp8_a_fp8')" \
  2>&1 | tee ${workspace_root_dir}/logs_regression_test/Meta_Llama_2_7b_w_fp8_a_fp8_import_hf.log

# Test 2: Load model with KV cache FP8
echo "Test 2: Loading model with KV cache FP8"
python3 -c "import vllm;from vllm import LLM;model = LLM(model='${workspace_root_dir}/examples/torch/language_modeling/llm_ptq/w_fp8_a_fp8_kv_fp8', kv_cache_dtype='fp8')" \
  2>&1 | tee ${workspace_root_dir}/logs_regression_test/Meta_Llama_2_7b_w_fp8_a_fp8_kv_fp8_import_hf.log
