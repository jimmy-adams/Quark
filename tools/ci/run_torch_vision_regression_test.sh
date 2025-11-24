#!/bin/bash
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

set -eo pipefail

if [ "$#" -lt 7 ]; then
    echo "Usage: $0 <model_name> <weights_url> [python_version] [onnxruntime_version] [pytorch_version] [hardware_type] [transformers_version]"
    exit 1
fi

MODEL_NAME="$1"
WEIGHTS_URL="$2"
PYTHON_VERSION="$3"
ONNXRUNTIME_VERSION="$4"
PYTORCH_VERSION="$5"
HARDWARE_TYPE="$6"
TRANSFORMERS_VERSION="$7"
PATH_OR_URL_TO_QUARK_WHEEL=${8:-""}


LOG_DIR="${WORKSPACE_ROOT_DIR}/logs_regression_test"
mkdir -p "$LOG_DIR"

source ${WORKSPACE_ROOT_DIR}/tools/ci/utils.sh
source ${WORKSPACE_ROOT_DIR}/tools/ci/install_quark.sh ${PYTHON_VERSION} ${WORKSPACE_ROOT_DIR} ${HARDWARE_TYPE}
conda_env_name="quark_reg_py${PYTHON_VERSION//./}_onnxruntime${ONNXRUNTIME_VERSION//./}_torch${PYTORCH_VERSION//./}_transformers${TRANSFORMERS_VERSION//./}"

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

set_conda ${PYTHON_VERSION} ${conda_env_name} ${WORKSPACE_ROOT_DIR} ${ONNXRUNTIME_VERSION} ${PYTORCH_VERSION} ${HARDWARE_TYPE} ${TRANSFORMERS_VERSION}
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
cd "${WORKSPACE_ROOT_DIR}/examples/torch/vision"
LOG_FILE="${LOG_DIR}/${MODEL_NAME}.log"

filename=$(basename "$WEIGHTS_URL")
if [ -e $filename ]; then
    echo "Filealready exists."
else
    echo "File does not exist. Then download"
    wget $WEIGHTS_URL
fi

SECONDS=0
CMD="python3 quantize.py --save_dir=./quant_result --model_name=$MODEL_NAME --pretrained="./"$filename --data_dir=${LOCAL_DATA_CACHE}/Imagenet --qat --early_stop"
echo "cmd"$CMD
eval "${CMD}" 2>&1 | tee -a "$LOG_FILE"
duration=$SECONDS
date -ud "@$duration" "+Time elapsed: %H:%M:%S" | tee -a "$LOG_FILE"
