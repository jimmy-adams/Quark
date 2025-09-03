#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
#!/bin/bash
# set -e

if [ -n "$WORKSPACE_ROOT_DIR" ]; then
    cd ${WORKSPACE_ROOT_DIR}/examples/torch/language_modeling/llm_ptq
    log_dir=${WORKSPACE_ROOT_DIR}/logs_regression_test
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
    ['Meta_Llama_3_8B']="${PRETRAINED_MODEL_DIR}meta-llama/Meta-Llama-3-8B" \
    ['chatglm3-6b']="${PRETRAINED_MODEL_DIR}THUDM/chatglm3-6b" \
    ['Meta_Llama_3.1_8B']="${PRETRAINED_MODEL_DIR}meta-llama/Meta-Llama-3.1-8B" \
    ['grok']="${PRETRAINED_MODEL_DIR}grok_layer_num_1" \
    ['Qwen_Qwen2-7B']="${PRETRAINED_MODEL_DIR}Qwen/Qwen2-7B" \
    ['Meta_Llama_3.2_1B_Instruct']="${PRETRAINED_MODEL_DIR}meta-llama/Llama-3.2-1B-Instruct" \
    ['Meta_Llama_3.2_3B_Instruct']="${PRETRAINED_MODEL_DIR}meta-llama/Llama-3.2-3B-Instruct"
    )
else
    PRETRAINED_MODEL_DIR="/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/"
    declare -A MODEL_DATAPATH=(
    ['Facebook_Opt_125m']="facebook/opt-125m" \
    ['Qwen_Qwen1.5-0.5B']="Qwen/Qwen1.5-0.5B" \
    ['Meta_Llama_2_7b']="${PRETRAINED_MODEL_DIR}meta-llama/Llama-2-7b-hf" \
    ['Meta_Llama_3_8B']="${PRETRAINED_MODEL_DIR}meta-llama/Meta-Llama-3-8B" \
    ['chatglm3-6b']="${PRETRAINED_MODEL_DIR}THUDM/chatglm3-6b" \
    ['Meta_Llama_3.1_8B']="${PRETRAINED_MODEL_DIR}meta-llama/Meta-Llama-3.1-8B" \
    ['grok']="${PRETRAINED_MODEL_DIR}grok_layer_num_1" \
    ['Qwen_Qwen2-7B']="${PRETRAINED_MODEL_DIR}Qwen/Qwen2-7B" \
    ['Meta_Llama_3.2_1B_Instruct']="${PRETRAINED_MODEL_DIR}meta-llama/Llama-3.2-1B-Instruct" \
    ['Meta_Llama_3.2_3B_Instruct']="${PRETRAINED_MODEL_DIR}meta-llama/Llama-3.2-3B-Instruct"
    )
fi

#verify cuda and quark
python -c 'import torch;print(torch.cuda.is_available())'
python -c 'import quark'
echo "HUGGINGFACE_HUB_CACHE in run_regression_test_export.sh is: ${HUGGINGFACE_HUB_CACHE}"
echo "HF_DATASETS_CACHE in run_regression_test_export.sh is: $HF_DATASETS_CACHE"
echo "CUDA_VISIBLE_DEVICES in run_regression_test_export.sh is: ${CUDA_VISIBLE_DEVICES}"

# install pkgs from llm_ptq
pip install -r requirements.txt
pip install -r ../llm_eval/requirements.txt

# Daily testing, functional testing

echo "${log_dir}/awq_memory_test.log"
python ./internal_scripts/awq_memory_test.py >> "${log_dir}/awq_memory_test.log" 2>&1

# Daily testing, model testing
declare -a order=(
'Facebook_Opt_125m' \
'Qwen_Qwen1.5-0.5B' \
'Meta_Llama_2_7b' \
'Meta_Llama_3_8B'
)

declare -a QCONFIG=(\
"Without_Quantization" \
"W_Int4_Per_Group_Sym" \
"W_FP8_A_FP8" \
"W_FP8_A_FP8_KV_Cache_FP8" \
"W_Int4_Per_Channel_Sym" \
"W_Int8_A_Int8_Per_Tensor_Sym_Dynamic" \
"W_Int8_A_Int8_Per_Tensor_Sym" \
"W_UInt4_A_Bfloat16_Per_Group_Asym" \
"W_UInt4_Per_Group_Asym_with_SmoothQuant" \
"W_UInt4_Per_Group_Asym_with_GPTQ" \
"W_UInt4_Per_Group_Asym_with_AWQ" \
"W_UInt4_Per_Group_Asym_with_Qronos"
)

# all export cases except quark_format are:
declare -A export_pairs=( \
    ["Facebook_Opt_125m+W_UInt4_A_Bfloat16_Per_Group_Asym"]="onnx" \
    ["Facebook_Opt_125m+W_Int4_Per_Group_Sym"]="onnx" \
    ["Facebook_Opt_125m+W_Int4_Per_Channel_Sym"]="onnx" \
    ["Facebook_Opt_125m+W_Int8_A_Int8_Per_Tensor_Sym"]="onnx" \
    ["Facebook_Opt_125m+W_FP8_A_FP8"]="onnx" \
    ["Facebook_Opt_125m+W_FP8_A_FP8_KV_Cache_FP8"]="onnx" \
    ["Facebook_Opt_125m+W_UInt4_Per_Group_Asym_with_SmoothQuant"]="onnx" \
    ["Facebook_Opt_125m+W_UInt4_Per_Group_Asym_with_AWQ"]="onnx" \
    ["Meta_Llama_2_7b+W_UInt4_Per_Group_Asym_with_AWQ"]="gguf"
)

declare -a schemes
schemes=(
    "w_int4_per_group_sym"
    "w_uint4_per_group_asym"
    "w_int8_a_int8_per_tensor_sym"
    "w_fp8_a_fp8"
    "w_mxfp4_a_mxfp4"
    "w_mxfp6_e3m2_a_mxfp6_e3m2"
    "w_mxfp6_e2m3_a_mxfp6_e2m3"
    "w_bfp16_a_bfp16"
    "w_mx6_a_mx6"
)

declare -a models_for_new_config=(
    "Facebook_Opt_125m"
    "Qwen_Qwen1.5-0.5B"
    "Meta_Llama_2_7b"
    "chatglm3-6b"
)

declare -a new_configs=(
    "w_mxfp4_a_mxfp4"
    "w_mxfp6_e3m2_a_mxfp6_e3m2"
    "w_mxfp6_e2m3_a_mxfp6_e2m3"
    "w_bfp16_a_bfp16"
    "w_mx6_a_mx6"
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
        OPT_EX=''
        OPT_EX_Q_F=''
        OPT_EX_Q_R=''
        if [[ $model_name != "Meta_Llama_3_8B" && $cfg != "Without_Quantization" && \
            $cfg != "W_Int8_A_Int8_Per_Tensor_Sym_Dynamic" && $cfg != "W_UInt4_Per_Group_Asym_with_GPTQ" && $cfg != "W_UInt4_Per_Group_Asym_with_SmoothQuant " ]]; then
            # the cases of export hf_format are:
            OPT_EX="${OPT_EX} --model_export hf_format"
            # the cases of export quark_format with real_quantized export_weight_format are:
            OPT_EX_Q_R="${OPT_EX_Q_R} --model_export quark_format"

            if [[ $model_name == 'Facebook_Opt_125m' && $cfg == 'W_UInt4_Per_Group_Asym_with_AWQ' ]];then
                OPT_EX_Q_F="${OPT_EX_Q_F} --model_export quark_format --export_weight_format fake_quantized"
            elif [[ $model_name == 'Qwen_Qwen1.5-0.5B' && $cfg == 'W_UInt4_Per_Group_Asym_with_SmoothQuant' ]];then
                OPT_EX_Q_F="${OPT_EX_Q_F} --model_export quark_format --export_weight_format fake_quantized"
            elif [[ $model_name == 'Meta_Llama_2_7b' && $cfg == 'W_FP8_A_FP8_KV_Cache_FP8' ]];then
                OPT_EX_Q_F="${OPT_EX_Q_F} --model_export quark_format --export_weight_format fake_quantized"
            fi
        fi
        # other export cases are:
        pair="${model_name}+${cfg}"
        if [[ -n "${export_pairs[$pair]}" ]]; then
            OPT_EX="${OPT_EX} --model_export ${export_pairs[$pair]}"
            if [[ ${OPT_EX_Q_F} != '' ]];then
                OPT_EX_Q_F="${OPT_EX_Q_F} --model_export ${export_pairs[$pair]}"
            fi
            OPT_EX_Q_R="${OPT_EX_Q_R} --model_export ${export_pairs[$pair]}"
            if [[ ${export_pairs[$pair]} == "gguf" ]]; then
                OPT_EX="${OPT_EX} --group_size 32"
                if [[ ${OPT_EX_Q_F} != '' ]];then
                    OPT_EX_Q_F="${OPT_EX_Q_F} --group_size 32"
                fi
                OPT_EX_Q_R="${OPT_EX_Q_R} --group_size 32"
            fi
        fi
        # quant cases are:
        if [[ $cfg == "Without_Quantization" ]];then
            OPT_BASIC="--model_dir $MODEL_DIR --skip_quantization"
        elif [[ $cfg == "W_Int8_A_Int8_Per_Tensor_Sym" ]];then
            OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_int8_a_int8_per_tensor_sym --num_calib_data 128"
        elif [[ $cfg == "W_Int8_A_Int8_Per_Tensor_Sym_Dynamic" ]];then
            OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_int8_a_int8_per_tensor_sym_dynamic --num_calib_data 128"
        elif [[ $cfg == "W_FP8_A_FP8_KV_Cache_FP8" ]];then
            OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_fp8_a_fp8 --kv_cache_dtype fp8 --num_calib_data 128"
        elif [[ $cfg == "W_FP8_A_FP8" ]];then
            OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_fp8_a_fp8 --num_calib_data 128"
        elif [[ $cfg == "W_Int4_Per_Channel_Sym" ]];then
            OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_int4_per_channel_sym --num_calib_data 128"
        elif [[ $cfg == "W_Int4_Per_Group_Sym" ]];then
            OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_int4_per_group_sym --num_calib_data 128"
        elif [[ $cfg == "W_UInt4_A_Bfloat16_Per_Group_Asym" ]];then
            OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_uint4_a_bfloat16_per_group_asym --num_calib_data 128"
        elif [[ $cfg == "W_UInt4_Per_Group_Asym_with_AWQ" ]];then
            OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_uint4_per_group_asym --num_calib_data 128 --quant_algo awq --dataset pileval_for_awq_benchmark --seq_len 512"
        elif [[ $cfg == "W_UInt4_Per_Group_Asym_with_GPTQ" ]];then
            OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_uint4_per_group_asym --num_calib_data 128 --quant_algo gptq --dataset wikitext_for_gptq_benchmark --seq_len 2048"
        elif [[ $cfg == "W_UInt4_Per_Group_Asym_with_Qronos" ]];then
            OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_uint4_per_group_asym --num_calib_data 128 --quant_algo qronos --dataset wikitext_for_gptq_benchmark --seq_len 2048"
        elif [[ $cfg == "W_UInt4_Per_Group_Asym_with_SmoothQuant" ]];then
            OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_uint4_per_group_asym --num_calib_data 128 --quant_algo smoothquant --dataset pileval_for_awq_benchmark --seq_len 512"
        fi
        if [[ $model_name != "Meta_Llama_3_8B" && $cfg != "Without_Quantization" && $cfg != "W_Int8_A_Int8_Per_Tensor_Sym_Dynamic" && $cfg != "W_UInt4_Per_Group_Asym_with_GPTQ" ]]; then
            # export hf_format
            SECONDS=0
            log_file="${log_dir}/${model_name}_${cfg}_export_hf.log"
            cmd="python3 internal_scripts/quantize_quark.py ${OPT_BASIC} ${OPT_EX} --output_dir export_hf_format >> ${log_file} 2>&1"
            # Adapting the new quantize_quark.py
            quant_scheme_param=$(echo "$cmd" | grep -oP '(?<=--quant_scheme\s)\w+' | tr '[:upper:]' '[:lower:]')
            in_array=false
            for scheme in "${schemes[@]}"; do
                if [ "$scheme" = "$quant_scheme_param" ]; then
                    in_array=true
                    break
                fi
            done
            if [ "$in_array" = true ]; then
                cmd=$(echo "$cmd" | sed 's/internal_scripts\///g')
            fi
            echo ${cmd} |tee -a ${log_file}
            eval ${cmd}
            date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}
            TOTAL_TIME=$((TOTAL_TIME+SECONDS))
            # import hf_format
            if [[ $cfg != "W_UInt4_A_Bfloat16_Per_Group_Asym" ]];then
                SECONDS=0
                cmd="python3 internal_scripts/quantize_quark.py --model_dir $MODEL_DIR --model_reload --import_file_format hf_format --import_model_dir export_hf_format >> ${log_file} 2>&1"
                # Adapting the new quantize_quark.py
                in_array=false
                for scheme in "${schemes[@]}"; do
                    if [ "$scheme" = "$quant_scheme_param" ]; then
                        in_array=true
                        break
                    fi
                done
                if [ "$in_array" = true ]; then
                    cmd=$(echo "$cmd" | sed 's/internal_scripts\///g')
                fi
                echo ${cmd} |tee -a ${log_file}
                eval ${cmd}
                date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}
                TOTAL_TIME=$((TOTAL_TIME+SECONDS))
            fi
            if [[ -d ./export_hf_format ]];then rm -r ./export_hf_format ;fi

            if [[ ${OPT_EX_Q_F} != '' ]];then
                # export quark_format with fake_quantized export_weight_format
                SECONDS=0
                log_file="${log_dir}/${model_name}_${cfg}_export_quarkfake.log"
                cmd="python3 internal_scripts/quantize_quark.py ${OPT_BASIC} ${OPT_EX_Q_F} --output_dir export_q_format_fake >> ${log_file} 2>&1"
                # Adapting the new quantize_quark.py
                quant_scheme_param=$(echo "$cmd" | grep -oP '(?<=--quant_scheme\s)\w+' | tr '[:upper:]' '[:lower:]')
                in_array=false
                for scheme in "${schemes[@]}"; do
                    if [ "$scheme" = "$quant_scheme_param" ]; then
                        in_array=true
                        break
                    fi
                done
                if [ "$in_array" = true ]; then
                    cmd=$(echo "$cmd" | sed 's/internal_scripts\///g')
                fi

                echo ${cmd} |tee -a ${log_file}
                eval ${cmd}
                # import quark_format with fake_quantized export_weight_format
                cmd="python3 internal_scripts/quantize_quark.py --model_dir $MODEL_DIR --model_reload --import_file_format quark_format --import_model_dir export_q_format_fake >> ${log_file} 2>&1"
                # Adapting the new quantize_quark.py
                in_array=false
                for scheme in "${schemes[@]}"; do
                    if [ "$scheme" = "$quant_scheme_param" ]; then
                        in_array=true
                        break
                    fi
                done
                if [ "$in_array" = true ]; then
                    cmd=$(echo "$cmd" | sed 's/internal_scripts\///g')
                fi
                echo ${cmd} |tee -a ${log_file}
                eval ${cmd}
                date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}
                TOTAL_TIME=$((TOTAL_TIME+SECONDS))
                if [[ -d ./export_q_format_fake ]];then rm -r ./export_q_format_fake ;fi
            fi
            # export quark_format with real_quantized export_weight_format
            SECONDS=0
            log_file="${log_dir}/${model_name}_${cfg}_export_quarkreal.log"
            cmd="python3 internal_scripts/quantize_quark.py ${OPT_BASIC} ${OPT_EX_Q_R} --output_dir export_q_format_real >> ${log_file} 2>&1"
            # Adapting the new quantize_quark.py
            quant_scheme_param=$(echo "$cmd" | grep -oP '(?<=--quant_scheme\s)\w+' | tr '[:upper:]' '[:lower:]')
            in_array=false
            for scheme in "${schemes[@]}"; do
                if [ "$scheme" = "$quant_scheme_param" ]; then
                    in_array=true
                    break
                fi
            done
            if [ "$in_array" = true ]; then
                cmd=$(echo "$cmd" | sed 's/internal_scripts\///g')
            fi
            echo ${cmd} |tee -a ${log_file}
            eval ${cmd}
            date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}
            TOTAL_TIME=$((TOTAL_TIME+SECONDS))
            # import quark_format with real_quantized export_weight_format
            if [[ $cfg != "W_UInt4_A_Bfloat16_Per_Group_Asym" ]];then
                SECONDS=0
                cmd="python3 internal_scripts/quantize_quark.py --model_dir $MODEL_DIR --model_reload --import_file_format quark_format --import_model_dir export_q_format_real >> ${log_file} 2>&1"
                # Adapting the new quantize_quark.py
                in_array=false
                for scheme in "${schemes[@]}"; do
                    if [ "$scheme" = "$quant_scheme_param" ]; then
                        in_array=true
                        break
                    fi
                done
                if [ "$in_array" = true ]; then
                    cmd=$(echo "$cmd" | sed 's/internal_scripts\///g')
                fi
                echo ${cmd} |tee -a ${log_file}
                eval ${cmd}
                date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}
                TOTAL_TIME=$((TOTAL_TIME+SECONDS))
            fi
            if [[ -d ./export_q_format_real ]];then rm -r ./export_q_format_real ;fi
        else
            SECONDS=0
            log_file="${log_dir}/${model_name}_${cfg}.log"
            cmd="python3 internal_scripts/quantize_quark.py ${OPT_BASIC} ${OPT_EX} --output_dir outputdir >> ${log_file} 2>&1"
            # Adapting the new quantize_quark.py
            quant_scheme_param=$(echo "$cmd" | grep -oP '(?<=--quant_scheme\s)\w+' | tr '[:upper:]' '[:lower:]')
            in_array=false
            for scheme in "${schemes[@]}"; do
                if [ "$scheme" = "$quant_scheme_param" ]; then
                    in_array=true
                    break
                fi
            done
            if [ "$in_array" = true ]; then
                cmd=$(echo "$cmd" | sed 's/internal_scripts\///g')
            fi
            echo ${cmd} |tee -a ${log_file}
            eval ${cmd}
            date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}
            TOTAL_TIME=$((TOTAL_TIME+SECONDS))
        fi
        # if [[ -d ./output_dir ]];then rm -r ./output_dir ;fi
    done
done


# new cases in release/0.5.0
NEW_OPT_CFGS=(
"w_bfp16_per_group_sym"
"w_fp8_per_channel_sym"
"w_int4_per_channel_asym"
"w_int4_per_group_asym"
"w_int8_per_tensor_mse"
"w_int8_per_tensor_percentile"
"w_mxfp4"
"w_mxfp6_e2m3"
"w_mxfp6_e3m2"
"w_mxint8"
"w_uint4_per_channel_asym"
"w_uint4_per_channel_sym"
"w_uint4_per_group_asym"
"w_uint8_per_tensor_mse"
"w_uint8_per_tensor_percentile"
"w_uint4_per_channel_a_int8_per_tensor_with_AWQ"
"w_uint4_per_channel_asym_with_AWQ"
"w_uint4_per_channel_asym_with_GPTQ"
"w_uint4_per_channel_asym_with_Qronos"
"w_uint4_per_group_a_int8_per_tensor_with_AWQ"
)

# export
NEW_OPT_EX=(
"w_fp8_per_channel_sym"
"w_int4_per_channel_asym"
"w_int4_per_group_asym"
"w_int8_per_tensor_mse"
"w_int8_per_tensor_percentile"
"w_uint4_per_channel_asym"
"w_uint4_per_channel_sym"
"w_uint4_per_group_asym"
"w_uint8_per_tensor_mse"
"w_uint8_per_tensor_percentile"
)

model_name='Facebook_Opt_125m'
for cfg in ${NEW_OPT_CFGS[@]};do
    OPT_EX=''
    OPT_EX_Q_F=''
    OPT_EX_Q_R=''
    MODEL_DIR=${MODEL_DATAPATH[${model_name}]}
    for item in "${NEW_OPT_EX[@]}"; do
      if [[ "$cfg" == "$item" ]]; then
        # the cases of export hf_format are:
        OPT_EX="--model_export onnx --model_export hf_format"
        # the cases of export quark_format with real_quantized export_weight_format are:
        OPT_EX_Q_R="--model_export onnx --model_export quark_format"
        break
      fi
    done

    if [[ $cfg == "w_bfp16_per_group_sym" ]]; then
        OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_bfp16_per_group_sym --num_calib_data 128"
    elif [[ $cfg == "w_fp8_per_channel_sym" ]]; then
        OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_fp8_per_channel_sym --num_calib_data 128"
    elif [[ $cfg == "w_int4_per_channel_asym" ]]; then
        OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_int4_per_channel_asym --num_calib_data 128"
    elif [[ $cfg == "w_int4_per_channel_sym" ]]; then
        OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_int4_per_channel_sym --num_calib_data 128"
    elif [[ $cfg == "w_int4_per_group_asym" ]]; then
        OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_int4_per_group_asym --num_calib_data 128"
    elif [[ $cfg == "w_int4_per_group_sym" ]]; then
        OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_int4_per_group_sym --num_calib_data 128"
    elif [[ $cfg == "w_int8_per_tensor_mse" ]]; then
        OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_int8_per_tensor_mse --num_calib_data 128"
    elif [[ $cfg == "w_int8_per_tensor_percentile" ]]; then
        OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_int8_per_tensor_percentile --num_calib_data 128"
    elif [[ $cfg == "w_mxfp4" ]]; then
        OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_mxfp4 --num_calib_data 128 --group_size 32"
    elif [[ $cfg == "w_mxfp6_e2m3" ]]; then
        OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_mxfp6_e2m3 --num_calib_data 128 --group_size 32"
    elif [[ $cfg == "w_mxfp6_e3m2" ]]; then
        OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_mxfp6_e3m2 --num_calib_data 128 --group_size 32"
    elif [[ $cfg == "w_mxint8" ]]; then
        OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_mxint8 --num_calib_data 128 --group_size 32"
    elif [[ $cfg == "w_uint4_per_channel_asym" ]]; then
        OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_uint4_per_channel_asym --num_calib_data 128"
    elif [[ $cfg == "w_uint4_per_channel_sym" ]]; then
        OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_uint4_per_channel_sym --num_calib_data 128"
    elif [[ $cfg == "w_uint4_per_group_asym" ]]; then
        OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_uint4_per_group_asym --num_calib_data 128"
    elif [[ $cfg == "w_uint8_per_tensor_mse" ]]; then
        OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_uint8_per_tensor_mse --num_calib_data 128"
    elif [[ $cfg == "w_uint8_per_tensor_percentile" ]]; then
        OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_uint8_per_tensor_percentile --num_calib_data 128"
    elif [[ $cfg == "w_uint4_per_channel_a_int8_per_tensor_with_AWQ" ]]; then
        OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_uint4_per_channel_a_int8_per_tensor --num_calib_data 128 --quant_algo awq --dataset pileval_for_awq_benchmark --seq_len 512"
    elif [[ $cfg == "w_uint4_per_channel_asym_with_AWQ" ]]; then
        OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_uint4_per_channel_asym --num_calib_data 128 --quant_algo awq --dataset pileval_for_awq_benchmark --seq_len 512"
    elif [[ $cfg == "w_uint4_per_channel_asym_with_GPTQ" ]]; then
        OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_uint4_per_channel_asym --num_calib_data 128 --quant_algo gptq --dataset wikitext_for_gptq_benchmark --seq_len 2048"
    elif [[ $cfg == "w_uint4_per_channel_asym_with_Qronos" ]]; then
        OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_uint4_per_channel_asym --num_calib_data 128 --quant_algo qronos --dataset wikitext_for_gptq_benchmark --seq_len 2048"
    elif [[ $cfg == "w_uint4_per_group_a_int8_per_tensor_with_AWQ" ]]; then
        OPT_BASIC="--model_dir $MODEL_DIR --quant_scheme w_uint4_per_group_a_int8_per_tensor --num_calib_data 128 --quant_algo awq --dataset pileval_for_awq_benchmark --seq_len 512"
    fi

    if [[ " ${NEW_OPT_EX[*]} " == *" $cfg "* ]]; then
        echo "need to export!!!  ${model_name} ${cfg} ${OPT_BASIC} ${OPT_EX}"
        # export hf_format
        SECONDS=0
        log_file="${log_dir}/${model_name}_${cfg}_export_hf.log"
        cmd="python3 internal_scripts/quantize_quark.py ${OPT_BASIC} ${OPT_EX} --output_dir export_hf_format >> ${log_file} 2>&1"
        # Adapting the new quantize_quark.py
        quant_scheme_param=$(echo "$cmd" | grep -oP '(?<=--quant_scheme\s)\w+' | tr '[:upper:]' '[:lower:]')
        in_array=false
        for scheme in "${schemes[@]}"; do
            if [ "$scheme" = "$quant_scheme_param" ]; then
                in_array=true
                break
            fi
        done
        if [ "$in_array" = true ]; then
            cmd=$(echo "$cmd" | sed 's/internal_scripts\///g')
        fi
        echo ${cmd} |tee -a ${log_file}
        eval ${cmd}
        # import hf_format
        cmd="python3 internal_scripts/quantize_quark.py --model_dir $MODEL_DIR --model_reload --import_file_format hf_format --import_model_dir export_hf_format >> ${log_file} 2>&1"
        # Adapting the new quantize_quark.py
        in_array=false
        for scheme in "${schemes[@]}"; do
            if [ "$scheme" = "$quant_scheme_param" ]; then
                in_array=true
                break
            fi
        done
        if [ "$in_array" = true ]; then
            cmd=$(echo "$cmd" | sed 's/internal_scripts\///g')
        fi
        echo ${cmd} |tee -a ${log_file}
        eval ${cmd}
        date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}
        TOTAL_TIME=$((TOTAL_TIME+SECONDS))
        if [[ -d ./export_hf_format ]];then rm -r ./export_hf_format ;fi
        # export quark_format with real_quantized export_weight_format
        SECONDS=0
        log_file="${log_dir}/${model_name}_${cfg}_export_quarkreal.log"
        cmd="python3 internal_scripts/quantize_quark.py ${OPT_BASIC} ${OPT_EX_Q_R} --output_dir export_q_format_real >> ${log_file} 2>&1"
        # Adapting the new quantize_quark.py
        quant_scheme_param=$(echo "$cmd" | grep -oP '(?<=--quant_scheme\s)\w+' | tr '[:upper:]' '[:lower:]')
        in_array=false
        for scheme in "${schemes[@]}"; do
            if [ "$scheme" = "$quant_scheme_param" ]; then
                in_array=true
                break
            fi
        done
        if [ "$in_array" = true ]; then
            cmd=$(echo "$cmd" | sed 's/internal_scripts\///g')
        fi
        echo ${cmd} |tee -a ${log_file}
        eval ${cmd}
        # import quark_format with real_quantized export_weight_format
        cmd="python3 internal_scripts/quantize_quark.py --model_dir $MODEL_DIR --model_reload --import_file_format quark_format --import_model_dir export_q_format_real >> ${log_file} 2>&1"
        # Adapting the new quantize_quark.py
        in_array=false
        for scheme in "${schemes[@]}"; do
            if [ "$scheme" = "$quant_scheme_param" ]; then
                in_array=true
                break
            fi
        done
        if [ "$in_array" = true ]; then
            cmd=$(echo "$cmd" | sed 's/internal_scripts\///g')
        fi
        echo ${cmd} |tee -a ${log_file}
        eval ${cmd}
        date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}
        TOTAL_TIME=$((TOTAL_TIME+SECONDS))
        if [[ -d ./export_q_format_real ]];then rm -r ./export_q_format_real ;fi
    else
        echo "do not need to export!!! ${model_name} ${cfg} ${OPT_BASIC} ${OPT_EX}"
        SECONDS=0
        log_file="${log_dir}/${model_name}_${cfg}.log"
        cmd="python3 internal_scripts/quantize_quark.py ${OPT_BASIC} ${OPT_EX} --output_dir outputdir >> ${log_file} 2>&1"
        # Adapting the new quantize_quark.py
        quant_scheme_param=$(echo "$cmd" | grep -oP '(?<=--quant_scheme\s)\w+' | tr '[:upper:]' '[:lower:]')
        in_array=false
        for scheme in "${schemes[@]}"; do
            if [ "$scheme" = "$quant_scheme_param" ]; then
                in_array=true
                break
            fi
        done
        if [ "$in_array" = true ]; then
            cmd=$(echo "$cmd" | sed 's/internal_scripts\///g')
        fi
        echo ${cmd} |tee -a ${log_file}
        eval ${cmd}
        date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}
        TOTAL_TIME=$((TOTAL_TIME+SECONDS))
    fi
done


model_name='chatglm3-6b'
MODEL_DIR=${MODEL_DATAPATH[${model_name}]}

SECONDS=0
log_file=${log_dir}/${model_name}_W_UInt4_Per_Group_Asym_with_AWQ.log
cmd="python3 internal_scripts/quantize_quark.py --model_dir $MODEL_DIR --output_dir output_dir --quant_scheme w_uint4_per_group_asym --num_calib_data 128 --quant_algo awq --dataset pileval_for_awq_benchmark --seq_len 512 >> ${log_file} 2>&1"
# Adapting the new quantize_quark.py
quant_scheme_param=$(echo "$cmd" | grep -oP '(?<=--quant_scheme\s)\w+' | tr '[:upper:]' '[:lower:]')
in_array=false
for scheme in "${schemes[@]}"; do
    if [ "$scheme" = "$quant_scheme_param" ]; then
        in_array=true
        break
    fi
done
if [ "$in_array" = true ]; then
    cmd=$(echo "$cmd" | sed 's/internal_scripts\///g')
fi
echo ${cmd} |tee -a ${log_file}
eval ${cmd}
date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}
TOTAL_TIME=$((TOTAL_TIME+SECONDS))

model_name='grok'
MODEL_DIR=${MODEL_DATAPATH[${model_name}]}

SECONDS=0
log_file=${log_dir}/${model_name}_W_UInt4_Per_Group_Asym_with_AWQ.log
cmd="python3 internal_scripts/quantize_quark.py --model_dir $MODEL_DIR --output_dir output_dir --quant_scheme w_uint4_per_group_asym --num_calib_data 128 --quant_algo awq --dataset pileval_for_awq_benchmark --seq_len 512 >> ${log_file} 2>&1"
# Adapting the new quantize_quark.py
quant_scheme_param=$(echo "$cmd" | grep -oP '(?<=--quant_scheme\s)\w+' | tr '[:upper:]' '[:lower:]')
in_array=false
for scheme in "${schemes[@]}"; do
    if [ "$scheme" = "$quant_scheme_param" ]; then
        in_array=true
        break
    fi
done
if [ "$in_array" = true ]; then
    cmd=$(echo "$cmd" | sed 's/internal_scripts\///g')
fi

echo ${cmd} |tee -a ${log_file}
eval ${cmd}
date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}
TOTAL_TIME=$((TOTAL_TIME+SECONDS))

# w_int8_a_int8_per_tensor_sym with rotation
rotation_model_names=('Meta_Llama_3.1_8B' 'Meta_Llama_2_7b' 'Meta_Llama_3_8B')
for model_name in ${rotation_model_names[@]};do
  MODEL_DIR=${MODEL_DATAPATH[${model_name}]}
  SECONDS=0
  log_file=${log_dir}/${model_name}_w_int8_a_int8_per_tensor_sym_with_rotation.log
  cmd="python3 internal_scripts/quantize_quark.py --model_dir $MODEL_DIR --output_dir output_dir --quant_scheme w_int8_a_int8_per_tensor_sym --num_calib_data 128 --quant_algo rotation --seq_len 512 >> ${log_file}
2>&1"
  echo ${cmd} |tee -a ${log_file}
  eval ${cmd}
  date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}
  TOTAL_TIME=$((TOTAL_TIME+SECONDS))
done

model_name='Qwen_Qwen2-7B'
MODEL_DIR=${MODEL_DATAPATH[${model_name}]}

SECONDS=0
log_file=${log_dir}/${model_name}_w_int4_per_group_sym_with_AWQ.log
cmd="python3 internal_scripts/quantize_quark.py --model_dir $MODEL_DIR --data_type bfloat16 --quant_scheme w_int4_per_group_sym --num_calib_data 128 --quant_algo awq --dataset pileval_for_awq_benchmark --seq_len 512 --output_dir ${model_name}-W_Int4-Per_Group-AWQ-BFloat16 >> ${log_file} 2>&1"
# Adapting the new quantize_quark.py
quant_scheme_param=$(echo "$cmd" | grep -oP '(?<=--quant_scheme\s)\w+' | tr '[:upper:]' '[:lower:]')
in_array=false
for scheme in "${schemes[@]}"; do
    if [ "$scheme" = "$quant_scheme_param" ]; then
        in_array=true
        break
    fi
done
if [ "$in_array" = true ]; then
    cmd=$(echo "$cmd" | sed 's/internal_scripts\///g')
fi

echo ${cmd} |tee -a ${log_file}
eval ${cmd}
date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}
TOTAL_TIME=$((TOTAL_TIME+SECONDS))

model_name='Meta_Llama_3.2_1B_Instruct'
MODEL_DIR=${MODEL_DATAPATH[${model_name}]}

SECONDS=0
log_file=${log_dir}/${model_name}_W_FP8_A_FP8_KV_Cache_FP8.log
cmd="python3 internal_scripts/quantize_quark.py --model_dir $MODEL_DIR --output_dir Llama-3.2-1B-Instruct-FP8-KV --quant_scheme w_fp8_a_fp8 --kv_cache_dtype fp8 --num_calib_data 128 --multi_gpu --custom_mode fp8 >> ${log_file} 2>&1"
# Adapting the new quantize_quark.py
quant_scheme_param=$(echo "$cmd" | grep -oP '(?<=--quant_scheme\s)\w+' | tr '[:upper:]' '[:lower:]')
in_array=false
for scheme in "${schemes[@]}"; do
    if [ "$scheme" = "$quant_scheme_param" ]; then
        in_array=true
        break
    fi
done
if [ "$in_array" = true ]; then
    cmd=$(echo "$cmd" | sed 's/internal_scripts\///g')
fi

echo ${cmd} |tee -a ${log_file}
eval ${cmd}
date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}
TOTAL_TIME=$((TOTAL_TIME+SECONDS))

model_name='Meta_Llama_3.2_3B_Instruct'
MODEL_DIR=${MODEL_DATAPATH[${model_name}]}

SECONDS=0
log_file=${log_dir}/${model_name}_W_FP8_A_FP8_KV_Cache_FP8.log
cmd="python3 internal_scripts/quantize_quark.py --model_dir $MODEL_DIR --output_dir Llama-3.2-3B-Instruct-FP8-KV --quant_scheme w_fp8_a_fp8 --kv_cache_dtype fp8 --num_calib_data 128 --multi_gpu --custom_mode fp8 >> ${log_file} 2>&1"
# Adapting the new quantize_quark.py
quant_scheme_param=$(echo "$cmd" | grep -oP '(?<=--quant_scheme\s)\w+' | tr '[:upper:]' '[:lower:]')
in_array=false
for scheme in "${schemes[@]}"; do
    if [ "$scheme" = "$quant_scheme_param" ]; then
        in_array=true
        break
    fi
done
if [ "$in_array" = true ]; then
    cmd=$(echo "$cmd" | sed 's/internal_scripts\///g')
fi

echo ${cmd} |tee -a ${log_file}
eval ${cmd}
date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}
TOTAL_TIME=$((TOTAL_TIME+SECONDS))

for model_name in "${models_for_new_config[@]}"; do
    for config in "${new_configs[@]}"; do
        MODEL_DIR=${MODEL_DATAPATH[$model_name]}
        case "$config" in
            "w_mxfp4_a_mxfp4"|"w_mxfp6_e3m2_a_mxfp6_e3m2"|"w_mxfp6_e2m3_a_mxfp6_e2m3")
                log_file="${log_dir}/${model_name}_${config}_export_hf.log"
                cmd="python3 quantize_quark.py --model_dir $MODEL_DIR --output_dir export_hf_format --quant_scheme $config --num_calib_data 32 --model_export hf_format >> ${log_file} 2>&1"
                SECONDS=0
                echo ${cmd} |tee -a ${log_file}
                eval ${cmd}
                date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}
                TOTAL_TIME=$((TOTAL_TIME+SECONDS))
                # import hf_format
                SECONDS=0
                cmd="python3 quantize_quark.py --model_dir $MODEL_DIR --model_reload --import_file_format hf_format --import_model_dir export_hf_format >> ${log_file} 2>&1"
                echo ${cmd} |tee -a ${log_file}
                eval ${cmd}
                date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}
                TOTAL_TIME=$((TOTAL_TIME+SECONDS))
                if [[ -d ./export_hf_format ]];then rm -r ./export_hf_format ;fi
                ;;
            "w_bfp16_a_bfp16"|"w_mx6_a_mx6")
                log_file="${log_dir}/${model_name}_${config}.log"
                cmd="python3 quantize_quark.py --model_dir $MODEL_DIR --output_dir outputdir --quant_scheme $config --num_calib_data 16 >> ${log_file} 2>&1"
                SECONDS=0
                echo ${cmd} |tee -a ${log_file}
                eval ${cmd}
                date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}
                TOTAL_TIME=$((TOTAL_TIME+SECONDS))
                ;;
        esac
    done
done

# w_fp8_per_channel_static_a_fp8_per_token_dynamic
model_name='Qwen_Qwen1.5-0.5B'
MODEL_DIR=${MODEL_DATAPATH[${model_name}]}

# export hf_format
SECONDS=0
log_file=${log_dir}/${model_name}_w_fp8_per_channel_static_a_fp8_per_token_dynamic_export_hf.log
cmd="python3 internal_scripts/quantize_quark.py --model_dir $MODEL_DIR --quant_scheme w_fp8_per_channel_static_a_fp8_per_token_dynamic --model_export hf_format --output_dir export_hf_format >> ${log_file} 2>&1"

echo ${cmd} |tee -a ${log_file}
eval ${cmd}
date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}
TOTAL_TIME=$((TOTAL_TIME+SECONDS))

# import hf_format
SECONDS=0
cmd="python3 internal_scripts/quantize_quark.py --model_dir $MODEL_DIR --model_reload --import_file_format hf_format --import_model_dir export_hf_format >> ${log_file} 2>&1"

echo ${cmd} |tee -a ${log_file}
eval ${cmd}
date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}
TOTAL_TIME=$((TOTAL_TIME+SECONDS))

echo "${TOTAL_TIME}" |tee -a ${log_dir}/llm_total_time.log
