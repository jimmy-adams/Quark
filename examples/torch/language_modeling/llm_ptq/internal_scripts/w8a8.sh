#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
set -e

export HIP_VISIBLE_DEVICES=2

MODEL_DIR="/group/amdneuralopt/huggingface/pretrained_models/meta-llama/Meta-Llama-3.1-8B-Instruct"
# MODEL_DIR="/group/amdneuralopt/huggingface/pretrained_models/meta-llama/Llama-2-7b-chat-hf"

export EXPORT_PATH=W8A8_Results/

MODEL_NAME="$EXPORT_PATH${MODEL_DIR##*/}"
echo $MODEL_NAME

echo -n "----  Without Quantization with float16  ----"
python3 quantize_quark.py --model_dir $MODEL_DIR --skip_quantization --output_dir $MODEL_NAME-Float16 --save_metrics_to_csv --metrics_output_dir $MODEL_NAME-Float16

echo -n "----  W8A8 smoothquant + static : weight: per-tensor, act: per-tensor  ----"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir $MODEL_NAME-w_int8_per_tensor_a_int8_per_tensor \
                          --quant_scheme w_int8_a_int8_per_tensor_sym \
                          --num_calib_data 128 \
                          --pre_quantization_optimization smoothquant \
                          --pre_quantization_optimization rotation \
                          --pre_optimization_config_file_path models/llama/smooth_fc_fc_config.json \
                          --model_export quark_safetensors \
                          --save_metrics_to_csv \
                          --metrics_output_dir $MODEL_NAME-w_int8_per_tensor_a_int8_per_tensor

echo -n "----  W8A8 smoothquant + static : weight: per-channel, act: per-tensor  ----"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir $MODEL_NAME-w_int8_per_channel_a_int8_per_tensor_sym \
                          --quant_scheme w_int8_per_channel_a_int8_per_tensor_sym \
                          --num_calib_data 128 \
                          --pre_quantization_optimization smoothquant \
                          --pre_quantization_optimization rotation \
                          --pre_optimization_config_file_path models/llama/smooth_fc_fc_config.json \
                          --model_export quark_safetensors \
                          --save_metrics_to_csv \
                          --metrics_output_dir $MODEL_NAME-w_int8_per_channel_a_int8_per_tensor_sym

echo -n "----  W8A8 smoothquant + dynamic: weight: per-channel, act: per-tensor dynamic ----"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir $MODEL_NAME-w_int8_per_channel_a_int8_per_tensor_dynamic \
                          --quant_scheme w_int8_per_channel_a_int8_per_tensor_dynamic \
                          --num_calib_data 128 \
                          --pre_quantization_optimization smoothquant \
                          --pre_quantization_optimization rotation \
                          --pre_optimization_config_file_path models/llama/smooth_fc_fc_config.json \
                          --model_export quark_safetensors \
                          --save_metrics_to_csv \
                          --metrics_output_dir $MODEL_NAME-w_int8_per_channel_a_int8_per_tensor_dynamic

echo -n "----  W8A8 smoothquant + dynamic: weight: per-channel, act: per-token dynamic ----"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir $MODEL_NAME-w_int8_per_channel_a_int8_per_token_dynamic \
                          --quant_scheme w_int8_a_int8_per_token_dynamic \
                          --num_calib_data 128 \
                          --pre_quantization_optimization smoothquant \
                          --pre_quantization_optimization rotation \
                          --pre_optimization_config_file_path models/llama/smooth_fc_fc_config.json \
                          --model_export quark_safetensors \
                          --save_metrics_to_csv \
                          --metrics_output_dir $MODEL_NAME-w_int8_per_channel_a_int8_per_token_dynamic

echo -n "----  W8A8 smoothquant + static : weight: per-tensor, act: per-tensor, kv_cache int8 per-tensor static ----"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir $MODEL_NAME-w_int8_per_tensor_a_int8_per_tensor_kv_cache_per_tensor_static \
                          --quant_scheme w_int8_a_int8_per_tensor_sym \
                          --num_calib_data 128 \
                          --pre_quantization_optimization smoothquant \
                          --pre_quantization_optimization rotation \
                          --pre_optimization_config_file_path models/llama/smooth_fc_fc_config.json \
                          --kv_cache_quant_scheme int8_per_tensor_static \
                            --model_export quark_safetensors \
                          --save_metrics_to_csv \
                          --metrics_output_dir $MODEL_NAME-w_int8_per_tensor_a_int8_per_tensor_kv_cache_per_tensor_static

echo -n "----  W8A8 smoothquant + static : weight: per-channel, act: per-tensor, kv_cache int8 per-tensor static ----"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir $MODEL_NAME-w_int8_per_channel_a_int8_per_tensor_kv_cache_per_tensor_static \
                          --quant_scheme w_int8_per_channel_a_int8_per_tensor_sym \
                          --num_calib_data 128 \
                          --pre_quantization_optimization smoothquant \
                          --pre_quantization_optimization rotation \
                          --pre_optimization_config_file_path models/llama/smooth_fc_fc_config.json \
                          --kv_cache_quant_scheme int8_per_tensor_static \
                            --model_export quark_safetensors \
                          --save_metrics_to_csv \
                          --metrics_output_dir $MODEL_NAME-w_int8_per_channel_a_int8_per_tensor_kv_cache_per_tensor_static

echo -n "----  W8A8 smoothquant + static : weight: per-channel, act: per-tensor, kv_cache int8 per-tensor dynamic ----"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir $MODEL_NAME-w_int8_per_channel_a_int8_per_tensor_kv_cache_per_tensor_dynamic \
                          --quant_scheme w_int8_per_channel_a_int8_per_tensor_dynamic \
                          --num_calib_data 128 \
                          --pre_quantization_optimization smoothquant \
                          --pre_quantization_optimization rotation \
                          --pre_optimization_config_file_path models/llama/smooth_fc_fc_config.json \
                          --kv_cache_quant_scheme int8_per_tensor_dynamic \
                            --model_export quark_safetensors \
                          --save_metrics_to_csv \
                          --metrics_output_dir $MODEL_NAME-w_int8_per_channel_a_int8_per_tensor_kv_cache_per_tensor_dynamic

echo -n "----  W8A8 smoothquant + static : weight: per-channel, act: per-token, kv_cache int8 per-token dynamic ----"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir $MODEL_NAME-w_int8_per_channel_a_int8_per_token_kv_cache_per_token_dynamic \
                          --quant_scheme w_int8_a_int8_per_token_dynamic \
                          --num_calib_data 128 \
                          --pre_quantization_optimization smoothquant \
                          --pre_quantization_optimization rotation \
                          --pre_optimization_config_file_path models/llama/smooth_fc_fc_config.json \
                          --kv_cache_quant_scheme int8_per_token \
                          --model_export quark_safetensors \
                          --save_metrics_to_csv \
                          --metrics_output_dir $MODEL_NAME-w_int8_per_channel_a_int8_per_token_kv_cache_per_token_dynamic
