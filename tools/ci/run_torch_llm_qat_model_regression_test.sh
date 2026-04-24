#!/bin/bash
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

set -eo pipefail

if [ "$#" -lt 9 ]; then
    echo "Usage: $0 <model_name> <model_path> <fsdp_config> <model_trust_remote_code> <python_version> <onnxruntime_version> <pytorch_version> <accelerator_version> <transformers_version> [eval_task] [eval_batch] [path_or_url_to_quark_wheel] [attn_implementation]"
    exit 1
fi

MODEL_NAME="$1"
MODEL_PATH="$2"
FSDP_CONFIG_NAME="$3"
MODEL_TRUST_REMOTE_CODE="$4"
PYTHON_VERSION="$5"
ONNXRUNTIME_VERSION="$6"
PYTORCH_VERSION="$7"
ACCELERATOR_VERSION="$8"
TRANSFORMERS_VERSION="$9"
EVAL_TASK="${10:-wikitext}"
EVAL_BATCH="${11:-4}"
PATH_OR_URL_TO_QUARK_WHEEL="${12:-""}"
ATTN_IMPLEMENTATION="${13:-""}"


IFS=',' read -r -a devices <<< "$CUDA_VISIBLE_DEVICES"
gpu1=${devices[0]:-}
gpu2=${devices[1]:-}
gpu3=${devices[2]:-}
gpu4=${devices[3]:-}

if [[ -z "$gpu1" || -z "$gpu2" || -z "$gpu3" || -z "$gpu4" ]]; then
    echo "Error: LLM QAT regression needs 4 GPUs, but CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    exit 1
fi

echo "gpu1=$gpu1"
echo "gpu2=$gpu2"
echo "gpu3=$gpu3"
echo "gpu4=$gpu4"


LOG_DIR="${WORKSPACE_ROOT_DIR}/logs_regression_test"
mkdir -p "${LOG_DIR}"

source ${WORKSPACE_ROOT_DIR}/tools/ci/utils.sh
source ${WORKSPACE_ROOT_DIR}/tools/ci/install_quark.sh ${PYTHON_VERSION} ${WORKSPACE_ROOT_DIR} ${ACCELERATOR_VERSION}
conda_env_name="quark-env"

set_conda ${PYTHON_VERSION} ${conda_env_name} ${WORKSPACE_ROOT_DIR} ${ONNXRUNTIME_VERSION} ${PYTORCH_VERSION} ${ACCELERATOR_VERSION} ${TRANSFORMERS_VERSION} "activate"
if [[ -n "${PATH_OR_URL_TO_QUARK_WHEEL}" ]]; then
    echo "Installing Quark from local wheel without code-coverage analysis..."
    if ! is_path "${PATH_OR_URL_TO_QUARK_WHEEL}"; then
        echo "${PATH_OR_URL_TO_QUARK_WHEEL} is not a valid quark file path."
        exit 1
    fi
    install_quark_from_wheel_file ${PATH_OR_URL_TO_QUARK_WHEEL}
else
    echo "Installing Quark from source without code-coverage analysis..."
    install_quark_from_current_src "false" ${WORKSPACE_ROOT_DIR}
fi

verify_quark_basic_import
clean_quark_torch_extensions_cache
# Need to precompile torch cpp ext to enable parallel testing
# Otherwise, parallel builds torch cpp ext. for each test would fail as they use the same Quark folder
verify_quark_import_with_kernel_build

cd ${WORKSPACE_ROOT_DIR}
pip install -r examples/torch/language_modeling/llm_qat/requirements.txt
pip install -r examples/contrib/llm_eval/requirements.txt
pip install "transformers==${TRANSFORMERS_VERSION}"
cd examples/torch/language_modeling/llm_qat

TOTAL_TIME=0
NUM_GPUS=4
BATCH_SIZE_PER_GPU=2
TOTAL_BATCH_SIZE=32
GRADIENT_ACC_STEPS=$((TOTAL_BATCH_SIZE / NUM_GPUS / BATCH_SIZE_PER_GPU))
NUM_EPOCHS=5
LR=2e-5
MAX_SEQ_LEN=512

FINETUNE_CHECKPOINT="./finetune_checkpoint"
OUTPUT_DIR="./exported_model"
FSDP_CONFIG="./fsdp_configs/${FSDP_CONFIG_NAME}"
mkdir -p "${FINETUNE_CHECKPOINT}"
rm -rf "${OUTPUT_DIR}"

MODEL_COMMON_ARGS=(--model "${MODEL_PATH}")
if [ "${MODEL_TRUST_REMOTE_CODE}" = "true" ]; then
    MODEL_COMMON_ARGS+=(--model_trust_remote_code)
fi
if [ -n "${ATTN_IMPLEMENTATION}" ]; then
    MODEL_COMMON_ARGS+=(--attn_implementation "${ATTN_IMPLEMENTATION}")
fi

run_and_log() {
    local log_file="$1"
    shift
    local duration=0
    SECONDS=0
    "$@" 2>&1 | tee "${log_file}"
    duration=$SECONDS
    date -ud "@${duration}" "+Time elapsed: %H:%M:%S" | tee -a "${log_file}"
    TOTAL_TIME=$((TOTAL_TIME + duration))
}

echo "pwd -> $(pwd)"

# Step 1: evaluate the non-quantized model.
EVAL_OUTPUT_PATH="${LOG_DIR}/llm_qat_${MODEL_NAME}_${EVAL_TASK//,/_}_non_quantized_eval_results.json"
LOG_FILE="${LOG_DIR}/llm_qat_${MODEL_NAME}_test_bf16.log"
run_and_log "${LOG_FILE}" \
    env CUDA_VISIBLE_DEVICES="${gpu1}" \
    python main.py \
        "${MODEL_COMMON_ARGS[@]}" \
        --output_dir "${FINETUNE_CHECKPOINT}" \
        --skip_quantization \
        --skip_finetune \
        --eval_result_output_path "${EVAL_OUTPUT_PATH}" \
        --per_device_eval_batch_size "${EVAL_BATCH}" \
        --eval_task "${EVAL_TASK}"

# Step 2: run QAT finetuning.
LOG_FILE="${LOG_DIR}/llm_qat_${MODEL_NAME}_finetune.log"
run_and_log "${LOG_FILE}" \
    env CUDA_VISIBLE_DEVICES="${gpu1},${gpu2},${gpu3},${gpu4}" \
    accelerate launch --num_processes="${NUM_GPUS}" main.py \
        --fsdp "full_shard auto_wrap" \
        --fsdp_config "${FSDP_CONFIG}" \
        "${MODEL_COMMON_ARGS[@]}" \
        --quant_scheme w_uint4_asym \
        --group_size 128 \
        --finetune_dataset wikitext \
        --num_train_epochs "${NUM_EPOCHS}" \
        --learning_rate "${LR}" \
        --finetune_seqlen "${MAX_SEQ_LEN}" \
        --per_device_train_batch_size "${BATCH_SIZE_PER_GPU}" \
        --per_device_eval_batch_size "${BATCH_SIZE_PER_GPU}" \
        --model_export hf_format \
        --output_dir "${FINETUNE_CHECKPOINT}" \
        --model_export_dir "${OUTPUT_DIR}" \
        --gradient_accumulation_steps "${GRADIENT_ACC_STEPS}" \
        --skip_evaluation

# Step 3: evaluate the quantized model.
EVAL_OUTPUT_PATH="${LOG_DIR}/llm_qat_${MODEL_NAME}_${EVAL_TASK//,/_}_quantized_eval_results.json"
LOG_FILE="${LOG_DIR}/llm_qat_${MODEL_NAME}_test_finetuned.log"
run_and_log "${LOG_FILE}" \
    env CUDA_VISIBLE_DEVICES="${gpu1}" \
    python main.py \
        "${MODEL_COMMON_ARGS[@]}" \
        --output_dir "${FINETUNE_CHECKPOINT}" \
        --skip_finetune \
        --model_reload \
        --import_model_dir "${OUTPUT_DIR}" \
        --eval_result_output_path "${EVAL_OUTPUT_PATH}" \
        --per_device_eval_batch_size "${EVAL_BATCH}" \
        --eval_task "${EVAL_TASK}"

rm -rf "${FINETUNE_CHECKPOINT}" "${OUTPUT_DIR}"
date -ud "@${TOTAL_TIME}" "+Time elapsed: %H:%M:%S" | tee -a "${LOG_DIR}/llm_qat_${MODEL_NAME}_total_time.log"
