#!/bin/bash
# set -e
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

# Initialize workspace and paths
if [ -n "$WORKSPACE_ROOT_DIR" ]; then
    cd ${WORKSPACE_ROOT_DIR}/examples/torch/language_modeling/llm_ptq
    log_dir=${WORKSPACE_ROOT_DIR}/logs_regression_test
    CONFIG_FILE_1=${WORKSPACE_ROOT_DIR}/examples/torch/language_modeling/llm_ptq/internal_scripts/regression_cfg_1.yml
    CONFIG_FILE_2=${WORKSPACE_ROOT_DIR}/examples/torch/language_modeling/llm_ptq/internal_scripts/regression_cfg_2.yml
else
    SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
    cd ${SCRIPT_DIR}/../
    log_dir=${SCRIPT_DIR}/../../../../../logs_regression_test
    CONFIG_FILE_1=${SCRIPT_DIR}/../../../../../examples/torch/language_modeling/llm_ptq/internal_scripts/regression_cfg_1.yml
    CONFIG_FILE_2=${SCRIPT_DIR}/../../../../../examples/torch/language_modeling/llm_ptq/internal_scripts/regression_cfg_2.yml
fi

echo "Current directory: $(pwd)"
mkdir -p "$log_dir"

# -----------------------------
# Model Paths Configuration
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
        ['Gemma3_1B']="${PRETRAINED_MODEL_DIR}google/gemma-3-1b-it"
        ['Gemma3_4B']="${PRETRAINED_MODEL_DIR}google/gemma-3-4b-it"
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

# Verify CUDA and Quark availability
python -c 'import torch;print(torch.cuda.is_available())'
python -c 'import quark'
echo "HUGGINGFACE_HUB_CACHE: ${HUGGINGFACE_HUB_CACHE}"
echo "HF_DATASETS_CACHE: $HF_DATASETS_CACHE"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"

# Install required packages
pip install -r requirements.txt
pip install -r ../llm_eval/requirements.txt

# Generate CSV configuration files for both config files
python internal_scripts/generate_cfg_csv.py --yaml internal_scripts/regression_cfg_1.yml internal_scripts/regression_cfg_2.yml --csv ${WORKSPACE_ROOT_DIR}/logs_regression_test/llm_config.csv

# Run AWQ memory test
SECONDS=0
python ./internal_scripts/awq_memory_test.py >> "${log_dir}/awq_memory_test.log" 2>&1
duration=$SECONDS
date -ud "@$duration" "+Time elapsed: %H:%M:%S" | tee -a "${log_dir}/awq_memory_test.log"

# ------------------------------
# Group Configuration
# ------------------------------
# Split CUDA_VISIBLE_DEVICES into first two and last two GPUs
echo "Original CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
IFS=',' read -ra GPU_ARRAY <<< "$CUDA_VISIBLE_DEVICES"

echo "GPU_ARRAY length: ${#GPU_ARRAY[@]}"
echo "GPU_ARRAY contents: ${GPU_ARRAY[@]}"

# Check if we have enough GPUs
if [ ${#GPU_ARRAY[@]} -lt 2 ]; then
    echo "Error: Not enough GPUs available. Found ${#GPU_ARRAY[@]} GPU(s), but need at least 2."
    exit 1
fi

# If we have only 2 GPUs, use both for group1 and skip group2
if [ ${#GPU_ARRAY[@]} -eq 2 ]; then
    echo "Warning: Only 2 GPUs available. Using both for group1 and skipping group2."
    GROUP1_GPUS="${GPU_ARRAY[0]},${GPU_ARRAY[1]}"
    GROUP2_GPUS=""
    GROUP1_NAME="group1"
    GROUP2_NAME=""
elif [ ${#GPU_ARRAY[@]} -eq 3 ]; then
    echo "Warning: Only 3 GPUs available. Using first 2 for group1 and last 1 for group2."
    GROUP1_GPUS="${GPU_ARRAY[0]},${GPU_ARRAY[1]}"
    GROUP2_GPUS="${GPU_ARRAY[2]}"
    GROUP1_NAME="group1"
    GROUP2_NAME="group2"
else
    # 4 or more GPUs - use first two for group1, next two for group2
    GROUP1_GPUS="${GPU_ARRAY[0]},${GPU_ARRAY[1]}"
    GROUP2_GPUS="${GPU_ARRAY[2]},${GPU_ARRAY[3]}"
    GROUP1_NAME="group1"
    GROUP2_NAME="group2"
fi

echo "Group 1 GPUs: $GROUP1_GPUS"
echo "Group 2 GPUs: $GROUP2_GPUS"

TOTAL_TIME_GROUP1=0
TOTAL_TIME_CPU_GROUP1=0
TOTAL_TIME_GROUP2=0
TOTAL_TIME_CPU_GROUP2=0

# Models that require --no_trust_remote_code flag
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

# Models that require multi-GPU support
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
run_model_with_gpu() {
    local cmd="$1"
    local model="$2"
    local cfg="$3"
    local stage="$4"   # export_hf / import_hf / export_onnx / export_gguf / quant
    local device="$5"
    local gpus="$6"
    local group_name="$7"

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

    # Add GPU environment variable to the command
    local full_cmd="CUDA_VISIBLE_DEVICES=$gpus $cmd"

    echo ">>> Running: $full_cmd"
    SECONDS=0
    eval "$full_cmd > $log_file 2>&1"
    duration=$SECONDS
    date -ud "@$duration" "+Time elapsed: %H:%M:%S" | tee -a "$log_file"

    # Update total time for the group
    if [ "$device" == "cpu" ]; then
        if [ "$group_name" == "$GROUP1_NAME" ]; then
            TOTAL_TIME_CPU_GROUP1=$((TOTAL_TIME_CPU_GROUP1 + duration))
        else
            TOTAL_TIME_CPU_GROUP2=$((TOTAL_TIME_CPU_GROUP2 + duration))
        fi
    else
        if [ "$group_name" == "$GROUP1_NAME" ]; then
            TOTAL_TIME_GROUP1=$((TOTAL_TIME_GROUP1 + duration))
        else
            TOTAL_TIME_GROUP2=$((TOTAL_TIME_GROUP2 + duration))
        fi
    fi
}

# ------------------------------
# Function to run a group
# ------------------------------
run_group() {
    local gpus="$1"
    local config_file="$2"
    local group_name="$3"

    echo "=== Starting $group_name with GPUs: $gpus ==="

    for CFG_NAME in $(yq eval '. | keys | .[]' "$config_file"); do
        script_path=$(yq eval ".${CFG_NAME}.script_path" "$config_file")
        export_flag=$(yq eval ".${CFG_NAME}.export" "$config_file")
        base_params=$(yq eval ".${CFG_NAME}.base_params" "$config_file")

        echo ">>> Processing cfg: $CFG_NAME in $group_name"

        if [ "$export_flag" == "true" ]; then
            # ----------------
            # HF models
            # ----------------
            if yq eval ".${CFG_NAME}.hf_models" "$config_file" &>/dev/null; then
                for model in $(yq eval ".${CFG_NAME}.hf_models[]" "$config_file"); do
                    model_dir="${MODEL_DATAPATH[$model]}"
                    output_dir="export_hf_format_${group_name}"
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
                    run_model_with_gpu "$export_cmd" "$model" "$CFG_NAME" "export_hf" "gpu" "$gpus" "$group_name"

                    # HF Import
                    import_cmd="python3 $script_path --model_dir $model_dir --model_reload --import_file_format hf_format --import_model_dir $output_dir $import_extra_params"
                    run_model_with_gpu "$import_cmd" "$model" "$CFG_NAME" "import_hf" "gpu" "$gpus" "$group_name"
                done
            fi

            # ----------------
            # ONNX models
            # ----------------
            if yq eval ".${CFG_NAME}.onnx_models" "$config_file" &>/dev/null; then
                for model in $(yq eval ".${CFG_NAME}.onnx_models[]" "$config_file"); do
                    model_dir="${MODEL_DATAPATH[$model]}"
                    output_dir="export_onnx_format_${group_name}"
                    extra_params=""
                    if needs_no_trust_remote_code "$model"; then
                        extra_params="$extra_params --no_trust_remote_code"
                    fi
                    if needs_multi_gpu "$model"; then
                        extra_params="$extra_params --multi_gpu"
                    fi

                    export_cmd="python3 $script_path --model_dir $model_dir $base_params --model_export onnx --output_dir $output_dir $extra_params"
                    run_model_with_gpu "$export_cmd" "$model" "$CFG_NAME" "export_onnx" "gpu" "$gpus" "$group_name"
                done
            fi

            # ----------------
            # GGUF models
            # ----------------
            if yq eval ".${CFG_NAME}.gguf_models" "$config_file" &>/dev/null; then
                for model in $(yq eval ".${CFG_NAME}.gguf_models[]" "$config_file"); do
                    model_dir="${MODEL_DATAPATH[$model]}"
                    output_dir="export_gguf_format_${group_name}"
                    extra_params=""
                    if needs_no_trust_remote_code "$model"; then
                        extra_params="$extra_params --no_trust_remote_code"
                    fi
                    if needs_multi_gpu "$model"; then
                        extra_params="$extra_params --multi_gpu"
                    fi

                    export_cmd="python3 $script_path --model_dir $model_dir $base_params --model_export gguf --output_dir $output_dir $extra_params"
                    run_model_with_gpu "$export_cmd" "$model" "$CFG_NAME" "export_gguf" "gpu" "$gpus" "$group_name"
                done
            fi

        else
            # ----------------
            # Only Quantization
            # ----------------
            quant_models_exist=$(yq eval ".${CFG_NAME}.quant_models" "$config_file" 2>/dev/null)
            if [ -n "$quant_models_exist" ] && [ "$quant_models_exist" != "null" ]; then
                for model in $(yq eval ".${CFG_NAME}.quant_models[]" "$config_file"); do
                    model_dir="${MODEL_DATAPATH[$model]}"
                    output_dir="outputdir_${group_name}"
                    extra_params=""
                    if needs_no_trust_remote_code "$model"; then
                        extra_params="$extra_params --no_trust_remote_code"
                    fi
                    if needs_multi_gpu "$model"; then
                        extra_params="$extra_params --multi_gpu"
                    fi

                    cmd="python3 $script_path --model_dir $model_dir $base_params --output_dir $output_dir $extra_params"
                    run_model_with_gpu "$cmd" "$model" "$CFG_NAME" "quant" "gpu" "$gpus" "$group_name"
                done
            else
                echo "ERROR: export is false but no quant_models found for cfg $CFG_NAME"
                exit 1
            fi
        fi

        # ------------------------------
        # Clean up output directories
        # ------------------------------
        for dir in export_hf_format_${group_name} export_onnx_format_${group_name} export_gguf_format_${group_name} outputdir_${group_name}; do
            [ -d "$dir" ] && rm -rf "$dir"
        done
    done

    echo "=== Completed $group_name ==="
}

# ------------------------------
# Main execution - run groups in parallel
# ------------------------------
echo "Starting parallel groups..."

# Start group 1 in background
if [ -n "$GROUP1_GPUS" ]; then
    run_group "$GROUP1_GPUS" "$CONFIG_FILE_1" "$GROUP1_NAME" &
    PID1=$!
else
    echo "Skipping group 1 - no GPUs assigned"
    PID1=""
fi

# Start group 2 in background
if [ -n "$GROUP2_GPUS" ]; then
    run_group "$GROUP2_GPUS" "$CONFIG_FILE_2" "$GROUP2_NAME" &
    PID2=$!
else
    echo "Skipping group 2 - no GPUs assigned"
    PID2=""
fi

# Wait for both groups to complete
echo "Waiting for groups to complete..."
if [ -n "$PID1" ]; then
    wait $PID1
    echo "Group 1 completed"
fi
if [ -n "$PID2" ]; then
    wait $PID2
    echo "Group 2 completed"
fi

echo "All groups completed!"

# Print summary
echo "Total non-CPU time for group1: ${TOTAL_TIME_GROUP1}s" | tee -a ${log_dir}/llm_total_time.log
echo "Total CPU time for group1: ${TOTAL_TIME_CPU_GROUP1}s" | tee -a ${log_dir}/llm_total_time.log
echo "Total non-CPU time for group2: ${TOTAL_TIME_GROUP2}s" | tee -a ${log_dir}/llm_total_time.log
echo "Total CPU time for group2: ${TOTAL_TIME_CPU_GROUP2}s" | tee -a ${log_dir}/llm_total_time.log
