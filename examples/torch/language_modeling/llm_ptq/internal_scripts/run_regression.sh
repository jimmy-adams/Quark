#!/bin/bash
# set -e
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

if [ -n "$WORKSPACE_ROOT_DIR" ]; then
    cd ${WORKSPACE_ROOT_DIR}/examples/torch/language_modeling/llm_ptq
    log_dir=${WORKSPACE_ROOT_DIR}/logs_regression_test
    CONFIG_FILE=${WORKSPACE_ROOT_DIR}/examples/torch/language_modeling/llm_ptq/internal_scripts/regression_cfg.yaml
else
    SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
    cd ${SCRIPT_DIR}/../
    log_dir=${SCRIPT_DIR}/../../../../../logs_regression_test
    CONFIG_FILE=${SCRIPT_DIR}/../../../../../examples/torch/language_modeling/llm_ptq/internal_scripts/regression_cfg.yaml
fi

mkdir -p "$log_dir"

# -----------------------------
# Model Paths
# -----------------------------
if [ -n "$PRETRAINED_MODEL_DIR" ]; then
    declare -A MODEL_DATAPATH=(
        ['Facebook_Opt_125m']="${PRETRAINED_MODEL_DIR}facebook/opt-125m"
        ['Meta_Llama_2_7b']="${PRETRAINED_MODEL_DIR}meta-llama/Llama-2-7b"
        ['chatglm3-6b']="${PRETRAINED_MODEL_DIR}THUDM/chatglm3-6b"
        ['Meta_Llama_3.1_8B']="${PRETRAINED_MODEL_DIR}meta-llama/Meta-Llama-3.1-8B"
        ['grok']="${PRETRAINED_MODEL_DIR}grok_layer_num_1"
        ['Gemma2_2B']="${PRETRAINED_MODEL_DIR}google/gemma-2-2b"
        ['Gemma3_270M']="${PRETRAINED_MODEL_DIR}google/gemma-3-270m"
        ['Phi-3-mini-128k-instruct']="${PRETRAINED_MODEL_DIR}microsoft/Phi-3-mini-128k-instruct"
        ['Phi-4-mini-instruct']="${PRETRAINED_MODEL_DIR}microsoft/Phi-4-mini-instruct"
        ['Mixtral-8x7B-Instruct-v0.1']="${PRETRAINED_MODEL_DIR}/mistralai/Mixtral-8x7B-Instruct-v0.1"
        ['GPT-OSS_20B']="${PRETRAINED_MODEL_DIR}openai/gpt-oss-20b"
        ['OLMo_1B']="${PRETRAINED_MODEL_DIR}allenai/OLMo-1B"
        ['Qwen2.5-0.5B-Instruct']="${PRETRAINED_MODEL_DIR}Qwen/Qwen2.5-0.5B-Instruct"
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
echo "HUGGINGFACE_HUB_CACHE: ${HUGGINGFACE_HUB_CACHE}"
echo "HF_DATASETS_CACHE: $HF_DATASETS_CACHE"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"

# Install required packages
pip install -r requirements.txt
pip install -r ../llm_eval/requirements.txt

# Generate latest cfg csv
python internal_scripts/generate_cfg_csv.py --yaml internal_scripts/regression_cfg.yaml --csv ${WORKSPACE_ROOT_DIR}/logs_regression_test/llm_config.csv

SECONDS=0
python ./internal_scripts/awq_memory_test.py >> "${log_dir}/awq_memory_test.log" 2>&1
duration=$SECONDS
date -ud "@$duration" "+Time elapsed: %H:%M:%S" | tee -a "${log_dir}/awq_memory_test.log"

TOTAL_TIME=0
TOTAL_TIME_CPU=0

NO_TRUST_MODELS=("Phi-3-mini-128k-instruct" "Phi-4-mini-instruct")
needs_no_trust_remote_code() {
    local model="$1"
    for m in "${NO_TRUST_MODELS[@]}"; do
        if [[ "$m" == "$model" ]]; then
            return 0
        fi
    done
    return 1
}

MULTI_GPU_MODELS=("Mixtral-8x7B-Instruct-v0.1" "GPT-OSS_20B")
needs_multi_gpu() {
    local model="$1"
    for m in "${MULTI_GPU_MODELS[@]}"; do
        if [[ "$m" == "$model" ]]; then
            return 0
        fi
    done
    return 1
}


# ------------------------------
# Unified run interface
# ------------------------------
run_model() {
    local cmd="$1"
    local model="$2"
    local cfg="$3"
    local stage="$4"   # export_hf / import_hf / export_onnx / export_gguf / quant
    local device="$5"

    # Determine log file name
    local log_file
    if [ "$stage" == "quant" ]; then
        log_file="${log_dir}/${model}_${cfg}.log"
    else
        log_file="${log_dir}/${model}_${cfg}_${stage}.log"
    fi
    if [ "$device" == "cpu" ]; then
        log_file="${log_file%.log}_cpu.log"
        cmd="$cmd --device cpu"
    fi

    echo ">>> Running: $cmd"
    SECONDS=0
    eval "$cmd > $log_file 2>&1"
    duration=$SECONDS
    date -ud "@$duration" "+Time elapsed: %H:%M:%S" | tee -a "$log_file"

    if [ "$device" == "cpu" ]; then
        TOTAL_TIME_CPU=$((TOTAL_TIME_CPU + duration))
    else
        TOTAL_TIME=$((TOTAL_TIME + duration))
    fi
}

# ------------------------------
# Main loop
# ------------------------------
for CFG_NAME in $(yq eval '. | keys | .[]' "$CONFIG_FILE"); do
    script_path=$(yq eval ".${CFG_NAME}.script_path" "$CONFIG_FILE")
    export_flag=$(yq eval ".${CFG_NAME}.export" "$CONFIG_FILE")
    base_params=$(yq eval ".${CFG_NAME}.base_params" "$CONFIG_FILE")

    echo ">>> Processing cfg: $CFG_NAME"

    if [ "$export_flag" == "true" ]; then
        # ----------------
        # HF models
        # ----------------
        if yq eval ".${CFG_NAME}.hf_models" "$CONFIG_FILE" &>/dev/null; then
            for model in $(yq eval ".${CFG_NAME}.hf_models[]" "$CONFIG_FILE"); do
                model_dir="${MODEL_DATAPATH[$model]}"
                output_dir="export_hf_format"
                extra_params=""
                import_extra_params=""
                if [ "$CFG_NAME" = "w_uint4_per_group_asym_with_awq" ] && [ "$model" = "Phi-3-mini-128k-instruct" ]; then
                    extra_params="--exclude_layers []"
                fi
                if needs_no_trust_remote_code "$model"; then
                    extra_params="$extra_params --no_trust_remote_code"
                    import_extra_params="$import_extra_params --no_trust_remote_code"
                fi
                if needs_multi_gpu "$model"; then
                    extra_params="$extra_params --multi_gpu"
                    import_extra_params="$import_extra_params --multi_gpu"
                fi

                # HF Export
                export_cmd="python3 $script_path --model_dir $model_dir $base_params --model_export hf_format --output_dir $output_dir $extra_params"
                run_model "$export_cmd" "$model" "$CFG_NAME" "export_hf"

                # HF Import
                import_cmd="python3 $script_path --model_dir $model_dir --model_reload --import_file_format hf_format --import_model_dir $output_dir $import_extra_params"
                run_model "$import_cmd" "$model" "$CFG_NAME" "import_hf"
            done
        fi

        # ----------------
        # ONNX models
        # ----------------
        if yq eval ".${CFG_NAME}.onnx_models" "$CONFIG_FILE" &>/dev/null; then
            for model in $(yq eval ".${CFG_NAME}.onnx_models[]" "$CONFIG_FILE"); do
                model_dir="${MODEL_DATAPATH[$model]}"
                output_dir="export_onnx_format"
                extra_params=""
                if needs_no_trust_remote_code "$model"; then
                    extra_params="$extra_params --no_trust_remote_code"
                fi
                if needs_multi_gpu "$model"; then
                    extra_params="$extra_params --multi_gpu"
                fi

                export_cmd="python3 $script_path --model_dir $model_dir $base_params --model_export onnx --output_dir $output_dir $extra_params"
                run_model "$export_cmd" "$model" "$CFG_NAME" "export_onnx"
            done
        fi

        # ----------------
        # GGUF models
        # ----------------
        if yq eval ".${CFG_NAME}.gguf_models" "$CONFIG_FILE" &>/dev/null; then
            for model in $(yq eval ".${CFG_NAME}.gguf_models[]" "$CONFIG_FILE"); do
                model_dir="${MODEL_DATAPATH[$model]}"
                output_dir="export_gguf_format"
                extra_params=""
                if needs_no_trust_remote_code "$model"; then
                    extra_params="$extra_params --no_trust_remote_code"
                fi
                if needs_multi_gpu "$model"; then
                    extra_params="$extra_params --multi_gpu"
                fi

                export_cmd="python3 $script_path --model_dir $model_dir $base_params --model_export gguf --output_dir $output_dir $extra_params"
                run_model "$export_cmd" "$model" "$CFG_NAME" "export_gguf"
            done
        fi

    else
        # ----------------
        # Only Quant
        # ----------------
        quant_models_exist=$(yq eval ".${CFG_NAME}.quant_models" "$CONFIG_FILE" 2>/dev/null)
        if [ -n "$quant_models_exist" ] && [ "$quant_models_exist" != "null" ]; then
            for model in $(yq eval ".${CFG_NAME}.quant_models[]" "$CONFIG_FILE"); do
                model_dir="${MODEL_DATAPATH[$model]}"
                output_dir="outputdir"
                extra_params=""
                if needs_no_trust_remote_code "$model"; then
                    extra_params="$extra_params --no_trust_remote_code"
                fi
                if needs_multi_gpu "$model"; then
                    extra_params="$extra_params --multi_gpu"
                fi

                cmd="python3 $script_path --model_dir $model_dir $base_params --output_dir $output_dir $extra_params"
                run_model "$cmd" "$model" "$CFG_NAME" "quant"
            done
        else
            echo "ERROR: export is false but no quant_models found for cfg $CFG_NAME"
            exit 1
        fi
    fi

    # ------------------------------
    # Clean up output directories
    # ------------------------------
    for dir in export_hf_format export_onnx_format export_gguf_format outputdir; do
        [ -d "$dir" ] && rm -rf "$dir"
    done
done

echo "Total non-CPU time: ${TOTAL_TIME}s" | tee -a ${log_dir}/llm_total_time.log
echo "Total CPU time: ${TOTAL_TIME_CPU}s" | tee -a ${log_dir}/llm_total_time_cpu.log
