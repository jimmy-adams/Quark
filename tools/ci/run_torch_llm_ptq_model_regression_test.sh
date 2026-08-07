#!/bin/bash
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

set -eo pipefail

if [ "$#" -lt 13 ]; then
    echo "Usage: $0 <cfg_name> <model_name> <model_path> <base_params> <quant_scheme> <quant_algo> [export_flag] [export_format] [python_version] [onnxruntime_version] [pytorch_version] [accelerator_version] [transformers_version] [path_or_url_to_quark_wheel]"
    exit 1
fi

CFG_NAME="$1"
MODEL_NAME="$2"
MODEL_PATH="$3"
BASE_PARAMS="$4"
# quant_scheme and quant_algo are first-class matrix fields kept next to
# base_params (which carries the remaining run params). They are appended to the
# quantization command only when set: quant_scheme is empty/"none" for the
# skip-quantization case, quant_algo is empty for schemes with no PTQ algorithm.
# Callers that still embed --quant_scheme / --quant_algo inside base_params leave
# these empty for back-compat.
QUANT_SCHEME="$5"
QUANT_ALGO="$6"
EXPORT_FLAG="$7"
EXPORT_FORMAT="$8"
PYTHON_VERSION="$9"
ONNXRUNTIME_VERSION="${10}"
PYTORCH_VERSION="${11}"
ACCELERATOR_VERSION="${12}"
TRANSFORMERS_VERSION="${13}"
PATH_OR_URL_TO_QUARK_WHEEL=${14:-"${QUARK_WHEEL_PATH_OR_URL:-}"}

SCHEME_PARAM=""
if [ -n "$QUANT_SCHEME" ] && [ "$QUANT_SCHEME" != "none" ]; then
    SCHEME_PARAM="--quant_scheme $QUANT_SCHEME"
fi
ALGO_PARAM=""
if [ -n "$QUANT_ALGO" ] && [ "$QUANT_ALGO" != "none" ]; then
    ALGO_PARAM="--quant_algo $QUANT_ALGO"
fi

# TODO: Remove once rocm7.2 support is dropped.
# Workaround for segfaults: https://github.com/ROCm/rocm-systems/issues/5071
# The patch https://github.com/ROCm/rocm-systems/pull/4066 is part of ROCm 7.14.
if [[ "$QUANT_ALGO" == *"gptq"* ]]; then
    export HSA_TOOLS_DISABLE_REGISTER=1
fi

LOG_DIR="${WORKSPACE_ROOT_DIR}/logs_regression_test"
mkdir -p "$LOG_DIR"

source ${WORKSPACE_ROOT_DIR}/tools/ci/utils.sh
source ${WORKSPACE_ROOT_DIR}/tools/ci/install_quark.sh ${PYTHON_VERSION} ${WORKSPACE_ROOT_DIR} ${ACCELERATOR_VERSION}
conda_env_name="quark-env"

if [ "$GITHUB_ACTIONS" = "True" ]; then
    echo "Running on GitHub Actions"
    # Define the minimum and maximum sleep duration in seconds
    MIN_SLEEP=10
    MAX_SLEEP=600

    # Generate a random number within the desired range
    # (RANDOM % (MAX - MIN + 1)) + MIN
    RANDOM_SLEEP=$(( ( RANDOM % (MAX_SLEEP - MIN_SLEEP + 1) ) + MIN_SLEEP ))

    echo "Sleeping for $RANDOM_SLEEP seconds..."
    sleep "$RANDOM_SLEEP"
    echo "Awake!"
else
    echo "Not running on GitHub Actions"
fi

set_conda ${PYTHON_VERSION} ${conda_env_name} ${WORKSPACE_ROOT_DIR} ${ONNXRUNTIME_VERSION} ${PYTORCH_VERSION} ${ACCELERATOR_VERSION} ${TRANSFORMERS_VERSION} "activate"
install_quark

verify_quark_basic_import
clean_quark_torch_extensions_cache
# Need to precompile torch cpp ext to enable parallel testing
# Otherwise, parallel builds torch cpp ext. for each test would fail as they use the same Quark folder
verify_quark_import_with_kernel_build


cd ${WORKSPACE_ROOT_DIR}
pip install -r examples/torch/language_modeling/llm_ptq/requirements.txt
if [ "${MODEL_NAME}" == "DeepSeek-OCR" ]; then
    echo "Installing flash-attn for DeepSeek-OCR ..."
    pip install --no-build-isolation -r examples/torch/language_modeling/llm_ptq/requirements-deepseek-ocr.txt
fi
pip install -r examples/contrib/llm_eval/requirements.txt
pip install transformers==${TRANSFORMERS_VERSION}
cd tools/ci/

OUTPUT_DIR="output_${MODEL_NAME}_${CFG_NAME}_${EXPORT_FORMAT}"
LOG_FILE="${LOG_DIR}/${MODEL_NAME}_${CFG_NAME}.log"

NO_TRUST_MODELS=("Phi-3-mini-128k-instruct" "Phi-4-mini-instruct" "DeepSeek-R1")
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
MULTI_GPU_MODELS=(
    "Mixtral-8x7B-Instruct-v0.1"
    "Meta-Llama-3.2-90B-Vision-Instruct"
    "c4ai-command-r-plus-08-2024"
    "Meta-Llama-3.3-70B-Instruct"
    "Qwen3-235B-A22B-Instruct-2507"
    "Qwen3-Coder-480B-A35B-Instruct"
    "MiniMax-M2.1"
    "MiniMax-M2.5"
    "MiniMax-M2.7"
    "GLM-4.7"
)
needs_multi_gpu() {
    local model="$1"
    for m in "${MULTI_GPU_MODELS[@]}"; do
        if [[ "$m" == "$model" ]]; then
            return 0
        fi
    done
    return 1
}

# Models that require multi-GPU support
MULTI_DEVICE_MODELS=(
    "DeepSeek-R1"
)
needs_multi_device() {
    local model="$1"
    for m in "${MULTI_DEVICE_MODELS[@]}"; do
        if [[ "$m" == "$model" ]]; then
            return 0
        fi
    done
    return 1
}

EXTRA_PARAMS=""
IMPORT_EXTRA_PARAMS=""
if [ "$EXPORT_FLAG" == "true" ]; then
    # Run export
    if needs_no_trust_remote_code "$MODEL_NAME"; then
        EXTRA_PARAMS="$EXTRA_PARAMS --no_trust_remote_code"
        IMPORT_EXTRA_PARAMS="$IMPORT_EXTRA_PARAMS --no_trust_remote_code"
    fi
    if needs_multi_gpu "$MODEL_NAME"; then
        EXTRA_PARAMS="$EXTRA_PARAMS --multi_gpu"
        IMPORT_EXTRA_PARAMS="$IMPORT_EXTRA_PARAMS --multi_gpu"
    fi
    if needs_multi_device "$MODEL_NAME"; then
        EXTRA_PARAMS="$EXTRA_PARAMS --multi_device"
        IMPORT_EXTRA_PARAMS="$IMPORT_EXTRA_PARAMS --multi_device"
    fi
    LOG_FILE="${LOG_DIR}/${MODEL_NAME}_${CFG_NAME}_export_${EXPORT_FORMAT}.log"
    SECONDS=0
    CMD="python3 ../../.github/scripts/_torch_llm_ptq_regression_tests/run_torch_quant.py --model_dir ${MODEL_PATH} ${BASE_PARAMS} ${SCHEME_PARAM} ${ALGO_PARAM} --model_export ${EXPORT_FORMAT} --output_dir ${OUTPUT_DIR} $EXTRA_PARAMS"
    echo ">>> Running Export: ${CMD}"
    eval "${CMD}" 2>&1 | tee -a "$LOG_FILE"
    duration=$SECONDS
    date -ud "@$duration" "+Time elapsed: %H:%M:%S" | tee -a "$LOG_FILE"

    if [ "$EXPORT_FORMAT" == "hf_format" ]; then
        if [ "${SKIP_QUARK_RELOAD:-false}" == "true" ]; then
            echo ">>> SKIP_QUARK_RELOAD=true, skip Quark import/reload for vLLM-evaluated case."
        else
            # Run import/reload test
            unset QUARK_EVAL_SAVE_TO_JSON_PATH
            LOG_FILE_IMPORT="${LOG_DIR}/${MODEL_NAME}_${CFG_NAME}_import_${EXPORT_FORMAT}.log"
            IMPORT_CMD="python3 ../../examples/torch/language_modeling/llm_ptq/quantize_quark.py --model_dir ${MODEL_PATH} --model_reload --import_model_dir ${OUTPUT_DIR} $IMPORT_EXTRA_PARAMS"
            if [ "$MODEL_NAME" == "GPT-OSS_20B" ] && [ "$QUANT_ALGO" == "awq" ]; then
                IMPORT_CMD="${IMPORT_CMD} --quant_algo awq"
            fi
            echo ">>> Running Import: ${IMPORT_CMD}"
            SECONDS=0
            eval "${IMPORT_CMD}" 2>&1 | tee -a "$LOG_FILE_IMPORT"
            duration=$SECONDS
            date -ud "@$duration" "+Time elapsed: %H:%M:%S" | tee -a "$LOG_FILE_IMPORT"
        fi
    fi
else
    # Run quantization
    if needs_no_trust_remote_code "$MODEL_NAME"; then
        EXTRA_PARAMS="$EXTRA_PARAMS --no_trust_remote_code"
    fi
    if needs_multi_gpu "$MODEL_NAME"; then
        EXTRA_PARAMS="$EXTRA_PARAMS --multi_gpu"
    fi
    if needs_multi_device "$MODEL_NAME"; then
        EXTRA_PARAMS="$EXTRA_PARAMS --multi_device"
    fi
    CMD="python3 ../../.github/scripts/_torch_llm_ptq_regression_tests/run_torch_quant.py --model_dir ${MODEL_PATH} ${BASE_PARAMS} ${SCHEME_PARAM} ${ALGO_PARAM} --output_dir ${OUTPUT_DIR} $EXTRA_PARAMS"
    echo ">>> Running Quantization: ${CMD}"
    SECONDS=0
    eval "${CMD}" 2>&1 | tee -a "$LOG_FILE"
    duration=$SECONDS
    date -ud "@$duration" "+Time elapsed: %H:%M:%S" | tee -a "$LOG_FILE"
fi

echo "Test finished."
if [ "${SKIP_CLEANUP}" != "true" ]; then
    [ -d "$OUTPUT_DIR" ] && rm -rf "$OUTPUT_DIR"
    echo "Cleaned up ${OUTPUT_DIR}"
else
    echo "SKIP_CLEANUP=true, keeping output at: $(pwd)/${OUTPUT_DIR}"
fi
