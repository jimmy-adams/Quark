#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
set -e
export CUDA_VISIBLE_DEVICES=0

MODEL_DIRS=(
    "facebook/Opt-125m"
    "Qwen/Qwen2-7B" \
    "microsoft/Phi-3-mini-4k-instruct" \
    "microsoft/Phi-3-mini-128k-instruct" \
    "EleutherAI/gpt-j-6b" \
    "microsoft/phi-2" \
    "Qwen/Qwen-7B" \
    "mistralai/Mistral-7B-v0.1" \
    "THUDM/chatglm3-6b" \
    "meta-llama/Llama-2-7b-chat-hf" \
    "meta-llama/Llama-2-13b-chat-hf" \
    "meta-llama/Meta-Llama-3.1-8B" \
    "eta-llama/Llama-3.2-1B" \
    "meta-llama/Llama-3.2-3B"
)

export EXPORT_PATH=OGA_JSON_SAFETENSORS/

for MODEL_DIR in "${MODEL_DIRS[@]}"
do
    MODEL_NAME="$EXPORT_PATH${MODEL_DIR##*/}"
    echo $MODEL_NAME

    echo -n "----  Without Quantization with Bfloat16  ----"
    python3 quantize_quark.py --model_dir $MODEL_DIR --data_type bfloat16 --skip_quantization --output_dir $MODEL_NAME-BFloat16

    # Recipe 1:
    #   Quantized Layers: All linear layers excluding "lm_head"(last_linear)
    #   Weight: int4 symmetric per-group, group_size=128
    #   Pre-trained Model data type: BFloat16
    echo -n "----  awq-int4-sym-g128-bf16  ----"
    python3 quantize_quark.py --model_dir $MODEL_DIR \
                            --data_type bfloat16 \
                            --quant_scheme w_int4_per_group_sym \
                            --num_calib_data 128 \
                            --quant_algo awq \
                            --dataset pileval_for_awq_benchmark \
                            --seq_len 512 \
                            --output_dir $MODEL_NAME-awq-int4-sym-g128-bf16-lmhead \
                            --save_ppl_to_txt \
                            --quant_algo_config_file_path models/qwen2/qwen2_7b_awq_config.json \
                            --model_export quark_safetensors \
                            # --device cpu \

    # Recipe 2:
    #   Quantized Layers: All linear layers excluding "lm_head"(last_linear)
    #   Weight: int4 symmetric per-group, group_size=-1 (which also means per channel)
    #   Pre-trained Model data type: BFloat16
    echo -n "----  awq-int4-sym-g128-bf16  ----"
    echo -n "W Int4 Sym, bfloat16, Per Channel, AWQ, group_size=-1"
    python3 quantize_quark.py --model_dir $MODEL_DIR \
                            --data_type bfloat16 \
                            --quant_scheme w_int4_per_group_sym \
                            --num_calib_data 128 \
                            --group_size -1 \
                            --quant_algo awq \
                            --dataset pileval_for_awq_benchmark \
                            --seq_len 512 \
                            --output_dir $MODEL_NAME-awq-int4-sym-g-1-bf16-lmhead \
                            --model_export quark_safetensors \
                            # --device cpu \

done
