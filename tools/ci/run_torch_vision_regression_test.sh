#!/bin/bash
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

set -eo pipefail

if [ "$#" -lt 7 ]; then
    echo "Usage: $0 <model_name> <weights_url> [python_version] [onnxruntime_version] [pytorch_version] [hardware_type] [transformers_version]"
    exit 1
fi

MODEL_NAME="$1"
weights_Url="$2"
PYTHON_VERSION="$3"
ONNXRUNTIME_VERSION="$4"
PYTORCH_VERSION="$5"
HARDWARE_TYPE="$6"
TRANSFORMERS_VERSION="$7"
path_or_url_to_quark_wheel=${8:-""}


LOG_DIR="${WORKSPACE_ROOT_DIR}/logs_regression_test"
mkdir -p "$LOG_DIR"

source ${WORKSPACE_ROOT_DIR}/tools/ci/utils.sh
source ${WORKSPACE_ROOT_DIR}/tools/ci/install_quark.sh ${PYTHON_VERSION} ${WORKSPACE_ROOT_DIR} ${HARDWARE_TYPE}
conda_env_name="quark_reg_py${python_version//./}_onnxruntime${ONNXRUNTIME_VERSION//./}_torch${PYTORCH_VERSION//./}"

# Define the minimum and maximum sleep duration in seconds
MIN_SLEEP=1
MAX_SLEEP=360

# Generate a random number within the desired range
# (RANDOM % (MAX - MIN + 1)) + MIN
RANDOM_SLEEP=$(( ( RANDOM % (MAX_SLEEP - MIN_SLEEP + 1) ) + MIN_SLEEP ))

echo "Sleeping for $RANDOM_SLEEP seconds..."
sleep "$RANDOM_SLEEP"
echo "Awake!"

set_conda ${PYTHON_VERSION} ${conda_env_name} ${WORKSPACE_ROOT_DIR} ${ONNXRUNTIME_VERSION} ${PYTORCH_VERSION} ${HARDWARE_TYPE} ${TRANSFORMERS_VERSION}
if [[ -n "${path_or_url_to_quark_wheel}" ]]; then
    echo "Installing Quark from local wheel without code-coverage analysis..."
    if ! is_path "${path_or_url_to_quark_wheel}"; then
        echo "${path_or_url_to_quark_wheel} is not a valid quark file path or url."
        exit 1
    fi
    install_quark_from_wheel_file ${path_or_url_to_quark_wheel}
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

filename=$(basename "$weights_Url")
if [ -e $filename ]; then
    echo "Filealready exists."
else
    echo "File does not exist. Then download"
    wget $weights_Url
fi

SECONDS=0
CMD="python3 quantize.py --save_dir=./quant_result --model_name=$MODEL_NAME --pretrained="./"$filename --data_dir=${LOCAL_DATA_CACHE}/Imagenet --qat --early_stop"
echo "cmd"$CMD
eval "${CMD}" 2>&1 | tee -a "$LOG_FILE"
echo "Test finished."
