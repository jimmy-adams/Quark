#!/bin/bash

#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

set -x
if [ -n "$WORKSPACE_ROOT_DIR" ]; then
    log_dir=${WORKSPACE_ROOT_DIR}/logs_regression_test
else
    SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
    log_dir=${SCRIPT_DIR}/../../../logs_regression_test
fi
if [ ! -d "$log_dir" ]; then
    mkdir -p "$log_dir"
fi

cd ../dynamic_quantization/opt/
python -m pip install -r requirements.txt

if [ ! -d "opt-125m" ]; then
    wget -P opt-125m https://huggingface.co/facebook/opt-125m/resolve/main/pytorch_model.bin
    wget -P opt-125m https://huggingface.co/facebook/opt-125m/resolve/main/config.json
    wget -P opt-125m https://huggingface.co/facebook/opt-125m/resolve/main/tokenizer_config.json
    wget -P opt-125m https://huggingface.co/facebook/opt-125m/resolve/main/vocab.json
    wget -P opt-125m https://huggingface.co/facebook/opt-125m/resolve/main/merges.txt
    wget -P opt-125m https://huggingface.co/facebook/opt-125m/resolve/main/generation_config.json
    wget -P opt-125m https://huggingface.co/facebook/opt-125m/resolve/main/special_tokens_map.json
fi

if [ ! -d "models" ]; then
    mkdir models && optimum-cli export onnx --model ./opt-125m --task text-generation ./models/
fi

cp -r models dynamic_quantized_models && rm dynamic_quantized_models/model.onnx
python quantize_model.py \
    --input_model_path models/model.onnx \
    --output_model_path dynamic_quantized_models/dynamic_quantized_model.onnx \
    --config UINT8_DYNAMIC_QUANT \
    > ${log_dir}/dynamic_opt-125m_quant_UINT8_DYNAMIC_QUANT.log 2>&1

python onnx_validate.py \
    --model_name_or_path dynamic_quantized_models/ \
    --per_gpu_eval_batch_size 1 \
    --block_size 2048 \
    --do_onnx_eval \
    --no_cuda \
    > ${log_dir}/dynamic_opt-125m_validate_UINT8_DYNAMIC_QUANT.log 2>&1

python -m pip uninstall -yr requirements.txt
cd ../../internal_scripts/
