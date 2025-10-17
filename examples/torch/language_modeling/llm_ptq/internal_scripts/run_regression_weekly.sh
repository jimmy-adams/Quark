#!/bin/bash
# set -e
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

set -e
set -x

python_version=${1}
if [[ -z "${python_version}" ]]; then
    echo "ERROR: The input python_version must be set, but is not set."
    exit 1
fi

workspace_root_dir=${2}
if [[ -z "${workspace_root_dir}" ]]; then
    echo "ERROR: The input workspace_root_dir must be set, but is not set."
    exit 1
fi

torch_version=${3}
if [[ -z "${torch_version}" ]]; then
    echo "ERROR: The input torch_version must be set, but is not set."
    exit 1
fi

onnxruntime_version=${4}
if [[ -z "${onnxruntime_version}" ]]; then
    echo "ERROR: The input onnxruntime_version must be set, but is not set."
    exit 1
fi

branch=${5}
if [[ -z "${branch}" ]]; then
    echo "ERROR: The input branch must be set, but is not set."
    exit 1
fi

hardware_type=${6,,}
if [[ -z "${hardware_type}" ]]; then
    echo "ERROR: The input hardware_type must be set, but is not set."
    exit 1
fi

source ${workspace_root_dir}/tools/ci/install_quark.sh ${python_version} ${workspace_root_dir} ${hardware_type}
conda_llm_env_name="quark_reg_py${python_version//./}_onnxruntime${onnxruntime_version//./}_torch${torch_version//./}_llm"
conda_results_env_name="quark_summarize_results"
log_dir=${workspace_root_dir}/logs_regression_test

if [ -n "$PRETRAINED_MODEL_DIR" ]; then
    declare -A MODEL_DATAPATH=(
    ['c4ai-command-r-plus-08-2024']="${PRETRAINED_MODEL_DIR}/CohereForAI/c4ai-command-r-plus-08-2024" \
    ['DeepSeek-R1']="${PRETRAINED_MODEL_DIR}/deepseek-ai/DeepSeek-R1" \
    ['Facebook_Opt_125m']="${PRETRAINED_MODEL_DIR}/facebook/opt-125m" \
    ['GPT-OSS_20B']="${PRETRAINED_MODEL_DIR}openai/gpt-oss-20b" \
    ['Meta_Llama_3.1_8B']="${PRETRAINED_MODEL_DIR}/meta-llama/Meta-Llama-3.1-8B" \
    ['Meta_Llama_2_7b_chat_hf']="${PRETRAINED_MODEL_DIR}/meta-llama/Llama-2-7b-chat-hf" \
    ['Meta_Llama_2_13b_chat_hf']="${PRETRAINED_MODEL_DIR}/meta-llama/Llama-2-13b-chat-hf" \
    ['Meta_Llama_3.2_1B']="${PRETRAINED_MODEL_DIR}/meta-llama/Llama-3.2-1B" \
    ['Meta_Llama_3.2_3B']="${PRETRAINED_MODEL_DIR}/meta-llama/Llama-3.2-3B" \
    ['Meta-Llama-3.2-90B-Vision-Instruct']="${PRETRAINED_MODEL_DIR}/meta-llama/Meta-Llama-3.2-90B-Vision-Instruct" \
    ['Meta-Llama-3.3-70B-Instruct']="${PRETRAINED_MODEL_DIR}/meta-llama/Llama-3.3-70B-Instruct" \
    ['Qwen_Qwen2_7B']="${PRETRAINED_MODEL_DIR}/Qwen/Qwen2-7B" \
    ['Qwen_Qwen2_7B']="${PRETRAINED_MODEL_DIR}/Qwen/Qwen2-7B" \
    ['Qwen_Qwen_7B']="${PRETRAINED_MODEL_DIR}/Qwen/Qwen-7B" \
    ['Qwen_Qwen1.5_MoE_A2.7B_Chat']="${PRETRAINED_MODEL_DIR}/Qwen/Qwen1.5-MoE-A2.7B-Chat" \
    ['Qwen_Qwen3_30B_A3B_Thinking_2507']="${PRETRAINED_MODEL_DIR}/Qwen/Qwen3-30B-A3B-Thinking-2507"
    ['chatglm3_6b']="${PRETRAINED_MODEL_DIR}/THUDM/chatglm3-6b" \
    ['Mistral_7B_v0.1']="${PRETRAINED_MODEL_DIR}/mistralai/Mistral-7B-v0.1" \
    ['Mistral_8x7B_Instruct_v0.1']="${PRETRAINED_MODEL_DIR}/mistralai/Mixtral-8x7B-Instruct-v0.1" \
    ['microsoft_Phi_3_mini_4k_instruct']="${PRETRAINED_MODEL_DIR}/microsoft/Phi-3-mini-4k-instruct" \
    ['microsoft_Phi_3_mini_128k_instruct']="${PRETRAINED_MODEL_DIR}/microsoft/Phi-3-mini-128k-instruct" \
    ['microsoft_phi_2']="${PRETRAINED_MODEL_DIR}/microsoft/phi-2" \
    ['EleutherAI_gpt_j_6b']="${PRETRAINED_MODEL_DIR}/EleutherAI/gpt-j-6b"
    )
else
    # TODO: config the modeldirs in oss env.
    PRETRAINED_MODEL_DIR="/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/"
    declare -A MODEL_DATAPATH=(
    ['c4ai-command-r-plus-08-2024']="${PRETRAINED_MODEL_DIR}/CohereForAI/c4ai-command-r-plus-08-2024" \
    ['DeepSeek-R1']="${PRETRAINED_MODEL_DIR}/deepseek-ai/DeepSeek-R1" \
    ['Facebook_Opt_125m']="facebook/opt-125m" \
    ['GPT-OSS_20B']="${PRETRAINED_MODEL_DIR}openai/gpt-oss-20b" \
    ['Meta_Llama_3.1_8B']="${PRETRAINED_MODEL_DIR}/meta-llama/Meta-Llama-3.1-8B" \
    ['Meta_Llama_2_7b_chat_hf']="${PRETRAINED_MODEL_DIR}/meta-llama/Llama-2-7b-chat-hf" \
    ['Meta_Llama_2_13b_chat_hf']="${PRETRAINED_MODEL_DIR}/meta-llama/Llama-2-13b-chat-hf" \
    ['Meta_Llama_3.2_1B']="${PRETRAINED_MODEL_DIR}/meta-llama/Llama-3.2-1B" \
    ['Meta_Llama_3.2_3B']="${PRETRAINED_MODEL_DIR}/meta-llama/Llama-3.2-3B" \
    ['Meta-Llama-3.2-90B-Vision-Instruct']="${PRETRAINED_MODEL_DIR}/meta-llama/Meta-Llama-3.2-90B-Vision-Instruct" \
    ['Meta-Llama-3.3-70B-Instruct']="${PRETRAINED_MODEL_DIR}/meta-llama/Llama-3.3-70B-Instruct" \
    ['Qwen_Qwen2_7B']="${PRETRAINED_MODEL_DIR}/Qwen/Qwen2-7B" \
    ['Qwen_Qwen_7B']="${PRETRAINED_MODEL_DIR}/Qwen/Qwen-7B" \
    ['Qwen_Qwen1.5_MoE_A2.7B_Chat']="${PRETRAINED_MODEL_DIR}/Qwen/Qwen1.5-MoE-A2.7B-Chat" \
    ['chatglm3_6b']="${PRETRAINED_MODEL_DIR}/THUDM/chatglm3-6b" \
    ['Mistral_7B_v0.1']="${PRETRAINED_MODEL_DIR}/mistralai/Mistral-7B-v0.1" \
    ['Mistral_8x7B_Instruct_v0.1']="${PRETRAINED_MODEL_DIR}/mistralai/Mixtral-8x7B-Instruct-v0.1" \
    ['microsoft_Phi_3_mini_4k_instruct']="${PRETRAINED_MODEL_DIR}/microsoft/Phi-3-mini-4k-instruct" \
    ['microsoft_Phi_3_mini_128k_instruct']="${PRETRAINED_MODEL_DIR}/microsoft/Phi-3-mini-128k-instruct" \
    ['microsoft_phi_2']="${PRETRAINED_MODEL_DIR}/microsoft/phi-2" \
    ['EleutherAI_gpt_j_6b']="${PRETRAINED_MODEL_DIR}/EleutherAI/gpt-j-6b"
    )
fi

record_env() {
    hostname=$(hostname)
    gcc_version=$(gcc --version | head -n1)
    # cuda_version=$(nvcc --version | grep "Cuda compilation tools")
    # in nightly whl: 0.8.1+787abaf+787abaf, in release whl: 0.8rc4+eb4094f
    # remove the current path from sys.path, otherwise it will import quark from current path.
    quark_version=$(python -c "
try:
    import sys
    sys.path = [p for p in sys.path if p != '']
    import quark
    print(f'{quark.__version__}+{quark.version.git_version}')
except Exception as e:
    print('unknown')
")
    torch_version=$(python -c 'import torch; print(torch.__version__)')
    echo -e "hostname: ${hostname} \ngcc_version: ${gcc_version} \nquark_version: ${quark_version} \ntorch_version: ${torch_version}" > ${log_dir}/quant_env.md
    echo -e "\n===== LLM ENV: ${conda_llm_env_name} =====" >> ${log_dir}/quant_env.md
    conda env export -n "${conda_llm_env_name}" >> ${log_dir}/quant_env.md 2>/dev/null || echo "Failed to export ${conda_llm_env_name}" >> ${log_dir}/quant_env.md
    conda run -n ${conda_llm_env_name} pip list >> ${log_dir}/quant_env.md
}

del_torch_in_requirements() {
    find "${workspace_root_dir}" -type f -name "requirements.txt" | while read file; do
        if grep -Eq '^(torch|torchvision)$' "${file}"; then
            echo "Removing lines containing only 'torch' or 'torchvision' from ${file}"
            sed -i -e '/^torch$/d' -e '/^torchvision$/d' "${file}"
        fi
    done
}

verify_envs() {
    echo "HUGGINGFACE_HUB_CACHE in test.sh is: ${HUGGINGFACE_HUB_CACHE}"
    echo "HF_DATASETS_CACHE in test.sh is: ${HF_DATASETS_CACHE}"
    echo "CUDA_VISIBLE_DEVICES in test.sh is: ${CUDA_VISIBLE_DEVICES}"
    echo "PRETRAINED_MODEL_DIR in test.sh is: ${PRETRAINED_MODEL_DIR}"
    echo "IMAGE_DATA_DIR in test.sh is: ${IMAGE_DATA_DIR}"
    echo "DEVICE in test.sh is: ${DEVICE}"
    echo "TEST_FROM_SOURCE in test.sh is: ${TEST_FROM_SOURCE}"
}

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

verify_envs
cd ${workspace_root_dir}
mkdir -p ${log_dir}
del_torch_in_requirements

set_conda ${python_version} ${conda_llm_env_name} ${workspace_root_dir} ${onnxruntime_version} ${torch_version} ${hardware_type}
if [[ -n "${TEST_FROM_SOURCE}" && ("${TEST_FROM_SOURCE}" == "1" || "${TEST_FROM_SOURCE,,}" == "true" || "${TEST_FROM_SOURCE,,}" == "yes") ]]; then
    install_quark_from_current_src "false" ${workspace_root_dir}
else
    install_quark_from_artifactory amd-quark ${branch}
fi
# One could not print(quark.__version__) when there is a folder named "quark" under ${workspace_root_dir}
if [[ -d "${workspace_root_dir}/quark" ]]; then
    parent_dir="$(dirname "${workspace_root_dir}")"
    echo "Found 'quark' directory under '${workspace_root_dir}', changing to parent directory: ${parent_dir}"
    cd "${parent_dir}" || {
        echo "ERROR: Failed to cd into '${parent_dir}'."
        exit 1
    }
    echo "Changed directory to: $(pwd)"
fi

verify_quark_basic_import
clean_quark_torch_extensions_cache
# Need to precompile torch cpp ext to enable parallel testing
# Otherwise, parallel builds torch cpp ext. for each test would fail as they use the same Quark folder
verify_quark_import_with_kernel_build
conda create --name ${conda_results_env_name} --clone ${conda_llm_env_name}
wget https://github.com/mikefarah/yq/releases/latest/download/yq_linux_amd64 -O /usr/local/bin/yq
chmod +x /usr/local/bin/yq
conda activate "${conda_llm_env_name}"

cd ${workspace_root_dir}/examples/torch/language_modeling/llm_ptq
# Install required packages
pip install -r requirements.txt
pip install -r ../llm_eval/requirements.txt
CONFIG_FILE=${workspace_root_dir}/examples/torch/language_modeling/llm_ptq/internal_scripts/regression_cfg_weekly.yaml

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

#verify cuda and quark
python -c 'import torch;print(torch.cuda.is_available())'
python -c 'import quark'
echo "HUGGINGFACE_HUB_CACHE: ${HUGGINGFACE_HUB_CACHE}"
echo "HF_DATASETS_CACHE: $HF_DATASETS_CACHE"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"

# Generate latest cfg csv
python internal_scripts/generate_cfg_csv.py --yaml internal_scripts/regression_cfg.yaml --csv ${WORKSPACE_ROOT_DIR}/logs_regression_test/llm_config.csv

SECONDS=0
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
