#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

set -e
export CUDA_VISIBLE_DEVICES=4

export MODEL_DIR=facebook/opt-125m
# TODO (meng): Use HF_HOME instead of /group/...
#              The path should be /group/amdneuralopt/huggingface/... instead of /group/ossmodelzoo/... or /group/ossdphi_algo_scratch_06/...

# export MODEL_DIR=facebook/opt-1.3b
# export MODEL_DIR=facebook/opt-6.7b
#export MODEL_DIR=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/meta-llama/Llama-2-7b
# export MODEL_DIR=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/meta-llama/Llama-2-13b-hf
# export MODEL_DIR=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/meta-llama/Meta-Llama-3-8B
# export MODEL_DIR=Qwen/Qwen-7B
# export MODEL_DIR=Qwen/Qwen1.5-0.5B
# export MODEL_DIR=Qwen/Qwen2-7B-instruct
# export MODEL_DIR=EleutherAI/gpt-j-6b
# export MODEL_DIR=THUDM/chatglm3-6b
# export MODEL_DIR=microsoft/phi-2
# export MODEL_DIR=microsoft/Phi-3-mini-4k-instruct
# export MODEL_DIR=microsoft/Phi-3-mini-128k-instruct
# export MODEL_DIR=mistralai/Mistral-7B-v0.1
# export MODEL_DIR=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/CohereForAI/c4ai-command-r-v01
# export MODEL_DIR=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/CohereForAI/c4ai-command-r-plus
# export MODEL_DIR=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/grok_layer_num_3
# export MODEL_DIR=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/dbrx-instruct

echo -n "--------------------------------------------\n"
echo -n "Evaluate Model Without quantization: PPL and Tasks"
python3 quantize_quark.py --model_dir $MODEL_DIR \
			                    --tasks arc_challenge,hellaswag,winogrande,arc_easy,lambada,piqa,mmlu,gsm8k_cot,truthfulqa \
			                    --num_fewshot 10 \
			                    --skip_quantization

echo -n "--------------------------------------------\n"
echo -n "Evaluate W8A8 Quantized model: PPL and Leaderboader Tasks"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --quant_scheme w_int8_a_int8_per_tensor_sym \
			  --tasks openllm \
                          --num_calib_data 128 \

echo -n "--------------------------------------------\n"
echo -n "Evaluate W8A8 Quantized model: PPL_for_KV_Cache"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --quant_scheme w_fp8_a_fp8 \
                          --kv_cache_dtype fp8 \
                          --use_ppl_eval_for_kv_cache \
                          --num_calib_data 128 \
