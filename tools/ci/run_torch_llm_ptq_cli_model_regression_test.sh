#!/bin/bash
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

set -eo pipefail

if [ "$#" -lt 11 ]; then
    echo "Usage: $0 <cfg_name> <model_name> <model_path> <base_params> <quant_scheme> <quant_algo> [python_version] [onnxruntime_version] [pytorch_version] [accelerator_version] [transformers_version] [path_or_url_to_quark_wheel]"
    exit 1
fi

CFG_NAME="$1"
MODEL_NAME="$2"
MODEL_PATH="$3"
BASE_PARAMS="$4"
# quant_scheme and quant_algo are first-class matrix fields kept next to
# base_params. Appended to the command only when set (quant_scheme empty/"none"
# for skip-quantization; quant_algo empty for schemes with no PTQ algorithm).
# Callers embedding these inside base_params leave them empty for back-compat.
QUANT_SCHEME="$5"
QUANT_ALGO="$6"
PYTHON_VERSION="$7"
ONNXRUNTIME_VERSION="$8"
PYTORCH_VERSION="$9"
ACCELERATOR_VERSION="${10}"
TRANSFORMERS_VERSION="${11}"
PATH_OR_URL_TO_QUARK_WHEEL=${12:-"${QUARK_WHEEL_PATH_OR_URL:-}"}

SCHEME_PARAM=""
if [ -n "$QUANT_SCHEME" ] && [ "$QUANT_SCHEME" != "none" ]; then
    SCHEME_PARAM="--quant_scheme $QUANT_SCHEME"
fi
ALGO_PARAM=""
if [ -n "$QUANT_ALGO" ] && [ "$QUANT_ALGO" != "none" ]; then
    ALGO_PARAM="--quant_algo $QUANT_ALGO"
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

# TODO: Use conda setup similar to tools/ci/unit_test.sh
cd ${WORKSPACE_ROOT_DIR}
pip install -r requirements-cli.txt

OUTPUT_DIR="output_${MODEL_NAME}_${CFG_NAME}_cli"
LOG_FILE="${LOG_DIR}/${MODEL_NAME}_${CFG_NAME}_cli.log"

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

EXTRA_PARAMS=""
    # Run export
if needs_no_trust_remote_code "$MODEL_NAME"; then
    EXTRA_PARAMS="$EXTRA_PARAMS --no_trust_remote_code"
fi
# TODO: Remove once rocm7.2 support is dropped.
# Workaround for segfaults: https://github.com/ROCm/rocm-systems/issues/5071
# The patch https://github.com/ROCm/rocm-systems/pull/4066 is part of ROCm 7.14.
if [[ "$ALGO_PARAM" == *"gptq"* ]]; then
    export HSA_TOOLS_DISABLE_REGISTER=1
fi
SECONDS=0
CMD="quark-cli torch-llm-ptq --model_dir ${MODEL_PATH} ${BASE_PARAMS} ${SCHEME_PARAM} ${ALGO_PARAM} --output_dir ${OUTPUT_DIR} $EXTRA_PARAMS"
echo ">>> Running Export: ${CMD}"
eval "${CMD}" 2>&1 | tee -a "$LOG_FILE"
duration=$SECONDS
date -ud "@$duration" "+Time elapsed: %H:%M:%S" | tee -a "$LOG_FILE"

echo "Test finished."
[ -d "$OUTPUT_DIR" ] && rm -rf "$OUTPUT_DIR"
echo "Cleaned up ${OUTPUT_DIR}"
