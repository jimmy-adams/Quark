#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

set -e
#!/bin/bash
export CUDA_VISIBLE_DEVICES=0,1,2,3

export HF_HOME=/group/amdneuralopt/dehtang/hf_cache

export MODEL_DIR=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/meta-llama/Llama-2-7b-hf
# export MODEL_DIR=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/meta-llama/Meta-Llama-3-8B
# export MODEL_DIR=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/Qwen/Qwen2.5-14B-Instruct
# export MODEL_DIR=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/CohereForAI/c4ai-command-r-08-2024
# export MODEL_DIR=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/facebook/opt-6.7b
# export MODEL_DIR=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/microsoft/Phi-3.5-mini-instruct
# export MODEL_DIR=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/THUDM/chatglm3-6b
# export MODEL_DIR=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/mistralai/Mixtral-8x7B-Instruct-v0.1



echo -n "--------------------------------------------\n"
echo -n "Without Pruning"
python3 main.py --model_dir $MODEL_DIR \
                          --multi_gpu \
                          --skip_pruning

echo -n "--------------------------------------------\n"
echo -n "Pruning Intermediate Size Of MLP "
python3  main.py --model_dir $MODEL_DIR \
                          --multi_gpu \
                          --pruning_algo "osscar" \
                          --batch_size 4 \
                          --num_calib_data 128 \
                          --save_pruned_model \
                          --save_dir save_dir

echo -n "--------------------------------------------\n"
echo -n "Pruning Intermediate Size Of MLP Then Tuning For Pruning"
python3  main.py --model_dir $MODEL_DIR \
                          --multi_gpu \
                          --pruning_algo "osscar" \
                          --batch_size 4 \
                          --num_calib_data 1024 \
                          --blockwise_tuning \
                          --save_pruned_model \
                          --save_dir save_dir
