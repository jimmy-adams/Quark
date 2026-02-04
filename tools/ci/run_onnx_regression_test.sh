#!/bin/bash
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

set -eo pipefail

NOTEBOOK_NAME="$1"
NOTEBOOK_PATH="$2"
WORKSPACE_ROOT_DIR="$3"
PYTHON_VERSION="$4"
ONNXRUNTIME_VERSION="$5"
PYTORCH_VERSION="$6"
ACCELERATOR_VERSION="$7"
TRANSFORMERS_VERSION="$8"
PATH_OR_URL_TO_QUARK_WHEEL=${9:-""}

echo "Regression Test passed in args: $@"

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
# clean_quark_torch_extensions_cache
# Need to precompile torch cpp ext to enable parallel testing
# Otherwise, parallel builds torch cpp ext. for each test would fail as they use the same Quark folder
verify_quark_import_with_kernel_build

pip install quark-dashboard --no-cache \
                            --trusted-host xcoartifactory.xilinx.com \
                            -i https://xcoartifactory.xilinx.com/artifactory/api/pypi/uai-pip-local/simple/

# TODO: Use conda setup similar to tools/ci/unit_test.sh
cd "${WORKSPACE_ROOT_DIR}/tutorials/onnx/${NOTEBOOK_PATH}"
LOG_FILE="${LOG_DIR}/${NOTEBOOK_NAME}.log"

log() {
  echo "$@" | tee -a "$LOG_FILE"
}

start=$(date +%s)

pip install -r requirements.txt
log "Running notebook: ${NOTEBOOK_NAME}.ipynb"

jupyter nbconvert \
  --to notebook \
  --debug \
  --execute \
  --ExecutePreprocessor.timeout=-1 \
  --ExecutePreprocessor.allow_errors=True \
  --TagRemovePreprocessor.enabled=False \
  "${NOTEBOOK_NAME}.ipynb" \
  2>&1 | tee -a "$LOG_FILE"

end=$(date +%s)
elapsed=$((end - start))
echo "Timestamp: $end"
date -ud "@$elapsed" "+Time elapsed: %H:%M:%S"

log "Test finished."
