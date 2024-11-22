#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
set -e
export CUDA_VISIBLE_DEVICES=0

MODEL_DIRS=(
    "/group/amdneuralopt/huggingface/pretrained_models/meta-llama/Llama-3.2-1B-Instruct" \
    "/group/amdneuralopt/huggingface/pretrained_models/meta-llama/Llama-3.2-3B-Instruct" \
    "/group/amdneuralopt/huggingface/pretrained_models/meta-llama/CodeLlama-7b-Instruct-hf" \
    "/group/amdneuralopt/huggingface/pretrained_models/amd/AMD-OLMo-1B-SFT-DPO" \
)

export EXPORT_PATH=OGA_JSON_SAFETENSORS/

for MODEL_DIR in "${MODEL_DIRS[@]}"
do
    MODEL_NAME="$EXPORT_PATH${MODEL_DIR##*/}"
    echo $MODEL_NAME

    echo -n "----  Without Quantization with Bfloat16  ----"
    python3 quantize_quark.py --model_dir $MODEL_DIR --data_type bfloat16 --skip_quantization --output_dir $MODEL_NAME-BFloat16 --save_metrics_to_csv

    # Recipe 1:
    #   Quantized Layers: All linear layers
    #   Weight: int4 symmetric per-group, group_size=128
    #   Activation: bfloat16
    #   Pre-trained Model data type: BFloat16
    #   Scale data type: BFloat16
    #   Zero point data type: Int32
    echo -n "----  awq-uint4-asym-g128-bf16-lmhead  ----"
    python3 quantize_quark.py --model_dir $MODEL_DIR \
                            --data_type bfloat16 \
                            --quant_scheme w_uint4_per_group_asym \
                            --num_calib_data 128 \
                            --quant_algo awq \
                            --dataset pileval_for_awq_benchmark \
                            --seq_len 512 \
                            --output_dir $MODEL_NAME-awq-uint4-asym-g128-bf16-lmhead \
                            --exclude_layers \
                            --model_export quark_safetensors \
                            --custom_mode awq \
                            --save_metrics_to_csv
                            # --device cpu

    # Recipe 2:
    #   Quantized Layers: All linear layers
    #   Weight: int4 symmetric per-group, group_size=32
    #   Activation: bfloat16
    #   Pre-trained Model data type: BFloat16
    #   Scale data type: BFloat16
    #   Zero point data type: Int32
    echo -n "----  awq-uint4-asym-g32-bf16-lmhead  ----"
    python3 quantize_quark.py --model_dir $MODEL_DIR \
                            --data_type bfloat16 \
                            --quant_scheme w_uint4_per_group_asym \
                            --num_calib_data 128 \
                            --group_size 32 \
                            --quant_algo awq \
                            --dataset pileval_for_awq_benchmark \
                            --seq_len 512 \
                            --output_dir $MODEL_NAME-awq-uint4-asym-g32-bf16-lmhead \
                            --exclude_layers \
                            --model_export quark_safetensors \
                            --custom_mode awq \
                            --save_metrics_to_csv
                            # --device cpu

done
