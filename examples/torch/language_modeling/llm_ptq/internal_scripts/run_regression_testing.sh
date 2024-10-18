#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
#!/bin/bash
set -e

[ -n "$1" ] && MODEL_ROOT_DIR="$1" || MODEL_ROOT_DIR="/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/"
[ -n "$2" ] && WKSPACE_ROOT_DIR="$2" || WKSPACE_ROOT_DIR="../../../../"
#verify cuda and quark
python -c 'import torch;print(torch.cuda.is_available())'
python -c 'import quark'
echo "HUGGINGFACE_HUB_CACHE in run_regression_test.sh is: $HUGGINGFACE_HUB_CACHE"
echo "HF_DATASETS_CACHE in run_regression_test.sh is: $HF_DATASETS_CACHE"
echo "CUDA_VISIBLE_DEVICES in run_regression_test.sh is: $CUDA_VISIBLE_DEVICES"

MODEL_DIRS=(
    "${MODEL_ROOT_DIR}facebook/opt-125m:Facebook_Opt_125m"
    "${MODEL_ROOT_DIR}Qwen/Qwen1.5-0.5B:Qwen_Qwen1.5-0.5B"
    "${MODEL_ROOT_DIR}meta-llama/Llama-2-7b:Meta_Llama_2_7b"
    "${MODEL_ROOT_DIR}meta-llama/Meta-Llama-3-8B:Meta_Llama_3_8B"
)

# Function to get the value before colon
get_model_dir() {
    local item="$1"
    echo "${item%%:*}"
}

# Function to get the value after colon
get_prefix() {
    local item="$1"
    echo "${item#*:}"
}

log_dir=${WKSPACE_ROOT_DIR}/logs_regression_test
if [ ! -d "$log_dir" ]; then
    mkdir -p "$log_dir"
fi

cd ${WKSPACE_ROOT_DIR}/examples/torch/language_modeling/llm_ptq
for item in "${MODEL_DIRS[@]}"
do
    MODEL_DIR=$(get_model_dir "$item")
    PREFIX=$(get_prefix "$item")

    echo -n "--------------------------------------------\n"
    echo -n "Without Quantization"
    python3 quantize_quark.py --model_dir $MODEL_DIR --skip_quantization > "${log_dir}/${PREFIX}_Without_Quantization.log"

    echo -n "--------------------------------------------\n"
    echo -n "W Int8 A Int8 Per Tensor Sym"
    python3 quantize_quark.py --model_dir $MODEL_DIR --output_dir output_dir --quant_scheme w_int8_a_int8_per_tensor_sym --num_calib_data 128 >> "${log_dir}/${PREFIX}_W_Int8_A_Int8_Per_Tensor_Sym.log"

    echo -n "--------------------------------------------\n"
    echo -n "W Int8 A Int8 Per Tensor  Sym Dynamic"
    python3 quantize_quark.py --model_dir $MODEL_DIR --output_dir output_dir --quant_scheme w_int8_a_int8_per_tensor_sym_dynamic --num_calib_data 128 >> "${log_dir}/${PREFIX}_W_Int8_A_Int8_Per_Tensor_Sym_Dynamic.log"

    echo -n "--------------------------------------------\n"
    echo -n "W FP8 A FP8 KV_Cache FP8"
    python3 quantize_quark.py --model_dir $MODEL_DIR --output_dir output_dir --quant_scheme w_fp8_a_fp8 --kv_cache_dtype fp8 --num_calib_data 128 >> "${log_dir}/${PREFIX}_W_FP8_A_FP8_KV_Cache_FP8.log"

    # echo -n "--------------------------------------------\n"
    # echo -n "Only KV_Cache FP8"
    # python3 quantize_quark.py --model_dir $MODEL_DIR --output_dir output_dir --kv_cache_dtype fp8 --num_calib_data 128 >> "${log_dir}/${PREFIX}_Only_KV_Cache_FP8.log"

    # echo -n "--------------------------------------------\n"
    # echo -n "Only W FP8 A FP8"
    # python3 quantize_quark.py --model_dir $MODEL_DIR --output_dir output_dir --quant_scheme w_fp8_a_fp8 --num_calib_data 128 >> "${log_dir}/${PREFIX}_Only_W_FP8_A_FP8.log"

    echo -n "--------------------------------------------\n"
    echo -n "W FP8 A FP8 O FP8"
    python3 quantize_quark.py --model_dir $MODEL_DIR --output_dir output_dir --quant_scheme w_fp8_a_fp8_o_fp8 --num_calib_data 128 >> "${log_dir}/${PREFIX}_W_FP8_A_FP8_O_FP8.log"

    echo -n "--------------------------------------------\n"
    echo -n "W Int4 Per Channel Sym"
    python3 quantize_quark.py --model_dir $MODEL_DIR --output_dir output_dir --quant_scheme w_int4_per_channel_sym --num_calib_data 128 >> "${log_dir}/${PREFIX}_W_Int4_Per_Channel_Sym.log"

    echo -n "--------------------------------------------\n"
    echo -n "W Int4 Per Group Sym"
    python3 quantize_quark.py --model_dir $MODEL_DIR --output_dir output_dir --quant_scheme w_int4_per_group_sym --num_calib_data 128 >> "${log_dir}/${PREFIX}_W_Int4_Per_Group_Sym.log"

    # echo -n "--------------------------------------------\n"
    # echo -n "W UInt4 Per Group Asym"
    # python3 quantize_quark.py --model_dir $MODEL_DIR --output_dir output_dir --quant_scheme w_uint4_per_group_asym --num_calib_data 128 >> "${log_dir}/${PREFIX}_W_UInt4_Per_Group_Asym.log"

    echo -n "--------------------------------------------\n"
    echo -n "W UInt4 A Bfloat16 Per Group Asym"
    python3 quantize_quark.py --model_dir $MODEL_DIR --output_dir output_dir --quant_scheme w_uint4_a_bfloat16_per_group_asym --num_calib_data 128 >> "${log_dir}/${PREFIX}_W_UInt4_A_Bfloat16_Per_Group_Asym.log"

    echo -n "--------------------------------------------\n"
    echo -n "W UInt4 Per Group Asym with AWQ"
    python3 quantize_quark.py --model_dir $MODEL_DIR --output_dir output_dir --quant_scheme w_uint4_per_group_asym --num_calib_data 128 --quant_algo awq --dataset pileval_for_awq_benchmark --seq_len 512 >> "${log_dir}/${PREFIX}_W_UInt4_Per_Group_Asym_with_AWQ.log"

    echo -n "--------------------------------------------\n"
    echo -n "W UInt4 Per Group Asym with GPTQ"
    python3 quantize_quark.py --model_dir $MODEL_DIR --output_dir output_dir --quant_scheme w_uint4_per_group_asym --num_calib_data 128 --quant_algo gptq --dataset wikitext_for_gptq_benchmark --seq_len 2048 >> "${log_dir}/${PREFIX}_W_UInt4_Per_Group_Asym_with_GPTQ.log"

    echo -n "--------------------------------------------\n"
    echo -n "W UInt4 Per Group Asym with SmoothQuant"
    python3 quantize_quark.py --model_dir $MODEL_DIR --output_dir output_dir --quant_scheme w_uint4_per_group_asym --num_calib_data 128 --pre_quantization_optimization smoothquant --dataset pileval_for_awq_benchmark --seq_len 512 >> "${log_dir}/${PREFIX}_W_UInt4_Per_Group_Asym_with_SmoothQuant.log"
done
