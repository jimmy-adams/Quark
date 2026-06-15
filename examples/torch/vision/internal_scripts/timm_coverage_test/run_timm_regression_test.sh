#!/bin/bash

#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

set -e
THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${THIS_DIR}/../../../../../tools/ci/utils.sh"
configure_ci_verbose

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

accelerator_version=${5,,}
if [[ -z "${accelerator_version}" ]]; then
    echo "ERROR: The input accelerator_version must be set, but is not set."
    exit 1
fi

transformers_version=${6}
if [[ -z "${transformers_version}" ]]; then
    echo "ERROR: The input transformers_version must be set, but is not set."
    exit 1
fi

source ${workspace_root_dir}/tools/ci/utils.sh
source ${workspace_root_dir}/tools/ci/install_quark.sh ${python_version} ${workspace_root_dir} ${accelerator_version}

configure_env_vars() {
    # In the CI under the docker image based on ubuntu 20.04, we need to link
    # gcov to build `onnxoptimizer` package that does not release a pre-built wheel
    # for python 3.12 (otherwise getting `undefined reference to `__gcov_init'`).
    # On a local env under ubuntu 24.04 there is no issue, so it is really env-specific here.
    if [[ "${python_version}" == "3.12" ]]; then
        echo "Python 3.12 detected, updating LDFLAGS for gcov"
        export LDFLAGS="-fprofile-arcs"
    fi

    echo "LDFLAGS=${LDFLAGS}"
    echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
    echo "HF_HOME in test.sh is: ${HF_HOME}"
    echo "LOCAL_DATA_CACHE in test.sh is: ${LOCAL_DATA_CACHE}"
}

configure_env_vars
conda_env_name="quark-env"

mkdir -p ${workspace_root_dir}/logs_regression_test

# Do NOT cd into ${workspace_root_dir} before the verify steps below: a wheel
# install (artifactory / URL) puts the generated quark/version.py only in
# site-packages, but the repo's own ./quark source tree (which lacks the
# build-time version.py) would shadow it for `python -c "import quark"` run from
# the workspace root, failing with "No module named 'quark.version'". Mirror the
# llm_ptq regression script: install + verify from the container's default CWD,
# then cd into the workspace only when launching the timm tests.
set_conda ${python_version} ${conda_env_name} ${workspace_root_dir} ${onnxruntime_version} ${torch_version} ${accelerator_version} ${transformers_version} "activate"
if [[ -n "${QUARK_WHEEL_PATH_OR_URL:-}" ]]; then
    echo "Installing Quark from wheel path/url without code-coverage analysis..."
    if ! is_path "${QUARK_WHEEL_PATH_OR_URL}" && ! is_url "${QUARK_WHEEL_PATH_OR_URL}"; then
        echo "${QUARK_WHEEL_PATH_OR_URL} is not a valid quark file path or url."
        exit 1
    fi
    install_quark_from_wheel_file "${QUARK_WHEEL_PATH_OR_URL}"
elif [[ -n "${QUARK_ARTIFACTORY_PACKAGE:-}" ]]; then
    echo "Installing Quark from artifactory (${QUARK_ARTIFACTORY_PACKAGE} ${QUARK_ARTIFACTORY_VERSION:-latest})..."
    install_quark_from_artifactory "${QUARK_ARTIFACTORY_PACKAGE}" "${QUARK_ARTIFACTORY_VERSION:-}"
else
    echo "Installing Quark from source without code-coverage analysis..."
    install_quark_from_current_src "false" ${workspace_root_dir}
fi

verify_quark_basic_import
clean_quark_torch_extensions_cache
# Need to precompile torch cpp ext to enable parallel testing
# Otherwise, parallel builds torch cpp ext. for each test would fail as they use the same Quark folder
verify_quark_import_with_kernel_build

cd ${workspace_root_dir}/examples/torch/vision/internal_scripts/timm_coverage_test
pip install -r requirements.txt
pip install accelerate

SECONDS=0
log_file=${workspace_root_dir}/logs_regression_test/rlog_timm.log
analyze_log_file=${workspace_root_dir}/logs_regression_test/analyze_timm.log
failed_model_log_dir=${workspace_root_dir}/logs_regression_test/
mkdir -p ${failed_model_log_dir}
python to_run_timm_test.py --gpus 0 2>&1|tee ${log_file}
date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}

(
set -o pipefail
python analysis_split.py ${log_file} --output-dir ${failed_model_log_dir} 2>&1 | tee ${analyze_log_file}
)
