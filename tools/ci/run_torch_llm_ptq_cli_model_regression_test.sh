#!/bin/bash
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

set -eo pipefail

if [ "$#" -lt 9 ]; then
    echo "Usage: $0 <cfg_name> <model_name> <model_path> <base_params> [python_version] [onnxruntime_version] [pytorch_version] [hardware_type] [transformers_version]"
    exit 1
fi

CFG_NAME="$1"
MODEL_NAME="$2"
MODEL_PATH="$3"
BASE_PARAMS="$4"
PYTHON_VERSION="$5"
ONNXRUNTIME_VERSION="$6"
PYTORCH_VERSION="$7"
HARDWARE_TYPE="$8"
TRANSFORMERS_VERSION="$9"
PATH_OR_URL_TO_QUARK_WHEEL=${10:-""}


LOG_DIR="${WORKSPACE_ROOT_DIR}/logs_regression_test"
mkdir -p "$LOG_DIR"

source ${WORKSPACE_ROOT_DIR}/tools/ci/utils.sh
source ${WORKSPACE_ROOT_DIR}/tools/ci/install_quark.sh ${PYTHON_VERSION} ${WORKSPACE_ROOT_DIR} ${HARDWARE_TYPE}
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

set_conda ${PYTHON_VERSION} ${conda_env_name} ${WORKSPACE_ROOT_DIR} ${ONNXRUNTIME_VERSION} ${PYTORCH_VERSION} ${HARDWARE_TYPE} ${TRANSFORMERS_VERSION} "activate"
if [[ -n "${PATH_OR_URL_TO_QUARK_WHEEL}" ]]; then
    echo "Installing Quark from local wheel without code-coverage analysis..."
    if ! is_path "${PATH_OR_URL_TO_QUARK_WHEEL}"; then
        echo "${PATH_OR_URL_TO_QUARK_WHEEL} is not a valid quark file path or url."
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

# TODO: Use conda setup similar to tools/ci/unit_test.sh
cd "${WORKSPACE_ROOT_DIR}/examples/torch/language_modeling/llm_ptq"
pip install -r requirements.txt
pip install -r ../../../contrib/llm_eval/requirements.txt
cd ${WORKSPACE_ROOT_DIR}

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
SECONDS=0
CMD="quark-cli torch-llm-ptq --model_dir ${MODEL_PATH} ${BASE_PARAMS} --output_dir ${OUTPUT_DIR} $EXTRA_PARAMS"
echo ">>> Running Export: ${CMD}"
eval "${CMD}" 2>&1 | tee -a "$LOG_FILE"
duration=$SECONDS
date -ud "@$duration" "+Time elapsed: %H:%M:%S" | tee -a "$LOG_FILE"

echo "Test finished."
[ -d "$OUTPUT_DIR" ] && rm -rf "$OUTPUT_DIR"
echo "Cleaned up ${OUTPUT_DIR}"
