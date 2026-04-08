#!/bin/bash
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
set -eo pipefail

if [ "$#" -lt 5 ]; then
    echo "Usage: $0 [python_version] [onnxruntime_version] [pytorch_version] [accelerator_version] [transformers_version]"
    exit 1
fi

PYTHON_VERSION="$1"
ONNXRUNTIME_VERSION="$2"
PYTORCH_VERSION="${3}"
ACCELERATOR_VERSION="${4}"
TRANSFORMERS_VERSION="${5}"
PATH_OR_URL_TO_QUARK_WHEEL=${6:-""}

LOG_DIR="${WORKSPACE_ROOT_DIR}/logs_regression_test"
mkdir -p "$LOG_DIR"

source ${WORKSPACE_ROOT_DIR}/tools/ci/utils.sh
source ${WORKSPACE_ROOT_DIR}/tools/ci/install_quark.sh ${PYTHON_VERSION} ${WORKSPACE_ROOT_DIR} ${ACCELERATOR_VERSION}
conda_env_name="quark-env"

set_conda ${PYTHON_VERSION} ${conda_env_name} ${WORKSPACE_ROOT_DIR} ${ONNXRUNTIME_VERSION} ${PYTORCH_VERSION} ${ACCELERATOR_VERSION} ${TRANSFORMERS_VERSION} "activate"
if [[ -n "${path_or_url_to_quark_wheel}" ]]; then
    echo "Installing Quark from local wheel without code-coverage analysis..."
    if ! is_path "${path_or_url_to_quark_wheel}"; then
        echo "${path_or_url_to_quark_wheel} is not a valid quark file path or url."
        exit 1
    fi
    install_quark_from_wheel_file ${path_or_url_to_quark_wheel}
else
    echo "Installing Quark from source without code-coverage analysis..."
    install_quark_from_current_src "false" ${workspace_root_dir}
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
cd ${WORKSPACE_ROOT_DIR}/tools/ci

SECONDS=0
pytest "${WORKSPACE_ROOT_DIR}/test/test_for_torch/test_awq_memory.py" -v 2>&1 | tee -a "${LOG_DIR}/test_awq_memory.log"
duration=$SECONDS
date -ud "@$duration" "+Time elapsed: %H:%M:%S" | tee -a "${LOG_DIR}/test_awq_memory.log"
