#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
#!/bin/bash
# set -e

if [ -n "$WKSPACE_ROOT_DIR" ]; then
    cd ${WKSPACE_ROOT_DIR}/examples/torch/language_modeling/llm_ptq
    log_dir=${WKSPACE_ROOT_DIR}/logs_regression_test
else
    SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
    cd ${SCRIPT_DIR}/../
    log_dir=${SCRIPT_DIR}/../../../../../logs_regression_test
fi

if [ -n "$PRETRAINED_MODEL_DIR" ]; then
    declare -A MODEL_DATAPATH=(
    ['Facebook_Opt_125m']="${PRETRAINED_MODEL_DIR}facebook/opt-125m" \
    ['Qwen_Qwen1.5-0.5B']="${PRETRAINED_MODEL_DIR}Qwen/Qwen1.5-0.5B" \
    ['Meta_Llama_2_7b']="${PRETRAINED_MODEL_DIR}meta-llama/Llama-2-7b" \
    ['Meta_Llama_3_8B']="${PRETRAINED_MODEL_DIR}meta-llama/Meta-Llama-3-8B"
    )
else
    PRETRAINED_MODEL_DIR="/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/"
    declare -A MODEL_DATAPATH=(
    ['Facebook_Opt_125m']="facebook/opt-125m" \
    ['Qwen_Qwen1.5-0.5B']="Qwen/Qwen1.5-0.5B" \
    ['Meta_Llama_2_7b']="${PRETRAINED_MODEL_DIR}meta-llama/Llama-2-7b-hf" \
    ['Meta_Llama_3_8B']="${PRETRAINED_MODEL_DIR}meta-llama/Meta-Llama-3-8B"
    )
fi

#verify cuda and quark
python -c 'import torch;print(torch.cuda.is_available())'
python -c 'import quark'
echo "HUGGINGFACE_HUB_CACHE in run_regression_test_export.sh is: $HUGGINGFACE_HUB_CACHE"
echo "HF_DATASETS_CACHE in run_regression_test_export.sh is: $HF_DATASETS_CACHE"
echo "CUDA_VISIBLE_DEVICES in run_regression_test_export.sh is: $CUDA_VISIBLE_DEVICES"

declare -a order=(
'Facebook_Opt_125m' \
'Qwen_Qwen1.5-0.5B' \
'Meta_Llama_2_7b' \
'Meta_Llama_3_8B'
)

declare -a QCONFIG=(\
"Without_Quantization" \
"W_Int4_Per_Group_Sym" \
"W_FP8_A_FP8_O_FP8" \
"W_FP8_A_FP8_KV_Cache_FP8" \
"W_Int4_Per_Channel_Sym" \
"W_Int8_A_Int8_Per_Tensor_Sym_Dynamic" \
"W_Int8_A_Int8_Per_Tensor_Sym" \
"W_UInt4_A_Bfloat16_Per_Group_Asym" \
"W_UInt4_Per_Group_Asym_with_SmoothQuant" \
"W_UInt4_Per_Group_Asym_with_GPTQ" \
"W_UInt4_Per_Group_Asym_with_AWQ"
)

# all export cases except quark_safetensors are:
declare -A export_pairs=( \
    ["Facebook_Opt_125m+W_UInt4_A_Bfloat16_Per_Group_Asym"]="onnx" \
    ["Facebook_Opt_125m+W_Int4_Per_Group_Sym"]="onnx" \
    ["Facebook_Opt_125m+W_Int4_Per_Channel_Sym"]="onnx" \
    ["Facebook_Opt_125m+W_Int8_A_Int8_Per_Tensor_Sym"]="onnx" \
    ["Facebook_Opt_125m+W_FP8_A_FP8_O_FP8"]="onnx" \
    ["Facebook_Opt_125m+W_FP8_A_FP8_KV_Cache_FP8"]="onnx" \
    ["Facebook_Opt_125m+W_UInt4_Per_Group_Asym_with_SmoothQuant"]="onnx" \
    ["Facebook_Opt_125m+W_UInt4_Per_Group_Asym_with_AWQ"]="onnx" \
    ["Meta_Llama_2_7b+W_Int4_Per_Group_Sym"]="vllm_adopted_safetensors" \
    ["Meta_Llama_2_7b+W_FP8_A_FP8_O_FP8"]="vllm_adopted_safetensors" \
    ["Meta_Llama_2_7b+W_FP8_A_FP8_KV_Cache_FP8"]="vllm_adopted_safetensors" \
    ["Meta_Llama_2_7b+W_UInt4_Per_Group_Asym_with_AWQ"]="gguf"
)

if [ ! -d "$log_dir" ]; then
    mkdir -p "$log_dir"
fi

TOTAL_TIME=0
echo "pwd -> $(pwd)"

for model_name in "${order[@]}"
do
    MODEL_DIR=${MODEL_DATAPATH[$model_name]}
    for cfg in ${QCONFIG[@]};do
        # the cases of export quark_safetensors are:
        OPT_EX=''
        if [[ $model_name != "Meta_Llama_3_8B" && $cfg != "Without_Quantization" && \
            $cfg != "W_Int8_A_Int8_Per_Tensor_Sym_Dynamic" && $cfg != "W_UInt4_Per_Group_Asym_with_GPTQ" ]]; then
            OPT_EX="${OPT_EX} --model_export quark_safetensors"
        fi
        # other export cases are:
        pair="${model_name}+${cfg}"
        if [[ -n "${export_pairs[$pair]}" ]]; then
            OPT_EX="${OPT_EX} --model_export ${export_pairs[$pair]}"
            if [[ ${export_pairs[$pair]} == "gguf" ]]; then
                OPT_EX="${OPT_EX} --group_size 32"
            fi
        fi
        # quant cases are:
        if [[ $cfg == "Without_Quantization" ]];then
            OPT_BASIC="--model_dir $MODEL_DIR --skip_quantization"
        elif [[ $cfg == "W_Int8_A_Int8_Per_Tensor_Sym" ]];then
            OPT_BASIC="--model_dir $MODEL_DIR --output_dir output_dir --quant_scheme w_int8_a_int8_per_tensor_sym --num_calib_data 128"
        elif [[ $cfg == "W_Int8_A_Int8_Per_Tensor_Sym_Dynamic" ]];then
            OPT_BASIC="--model_dir $MODEL_DIR --output_dir output_dir --quant_scheme w_int8_a_int8_per_tensor_sym_dynamic --num_calib_data 128"
        elif [[ $cfg == "W_FP8_A_FP8_KV_Cache_FP8" ]];then
            OPT_BASIC="--model_dir $MODEL_DIR --output_dir output_dir --quant_scheme w_fp8_a_fp8 --kv_cache_dtype fp8 --num_calib_data 128"
        elif [[ $cfg == "W_FP8_A_FP8_O_FP8" ]];then
            OPT_BASIC="--model_dir $MODEL_DIR --output_dir output_dir --quant_scheme w_fp8_a_fp8_o_fp8 --num_calib_data 128"
        elif [[ $cfg == "W_Int4_Per_Channel_Sym" ]];then
            OPT_BASIC="--model_dir $MODEL_DIR --output_dir output_dir --quant_scheme w_int4_per_channel_sym --num_calib_data 128"
        elif [[ $cfg == "W_Int4_Per_Group_Sym" ]];then
            OPT_BASIC="--model_dir $MODEL_DIR --output_dir output_dir --quant_scheme w_int4_per_group_sym --num_calib_data 128"
        elif [[ $cfg == "W_UInt4_A_Bfloat16_Per_Group_Asym" ]];then
            OPT_BASIC="--model_dir $MODEL_DIR --output_dir output_dir --quant_scheme w_uint4_a_bfloat16_per_group_asym --num_calib_data 128"
        elif [[ $cfg == "W_UInt4_Per_Group_Asym_with_AWQ" ]];then
            OPT_BASIC="--model_dir $MODEL_DIR --output_dir output_dir --quant_scheme w_uint4_per_group_asym --num_calib_data 128 --quant_algo awq --dataset pileval_for_awq_benchmark --seq_len 512"
        elif [[ $cfg == "W_UInt4_Per_Group_Asym_with_GPTQ" ]];then
            OPT_BASIC="--model_dir $MODEL_DIR --output_dir output_dir --quant_scheme w_uint4_per_group_asym --num_calib_data 128 --quant_algo gptq --dataset wikitext_for_gptq_benchmark --seq_len 2048"
        elif [[ $cfg == "W_UInt4_Per_Group_Asym_with_SmoothQuant" ]];then
            OPT_BASIC="--model_dir $MODEL_DIR --output_dir output_dir --quant_scheme w_uint4_per_group_asym --num_calib_data 128 --pre_quantization_optimization smoothquant --dataset pileval_for_awq_benchmark --seq_len 512"
        fi
        SECONDS=0
        log_file="${log_dir}/${model_name}_${cfg}.log"
        cmd="python3 quantize_quark.py ${OPT_BASIC} ${OPT_EX} >> ${log_file} 2>&1"
        echo ${cmd} |tee ${log_file}
        eval ${cmd}
        date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}
        TOTAL_TIME=$((TOTAL_TIME+SECONDS))
        # if [[ -d ./output_dir ]];then rm -r ./output_dir ;fi
    done
done
echo "${TOTAL_TIME}" |tee -a ${log_dir}/llm_total_time.log
