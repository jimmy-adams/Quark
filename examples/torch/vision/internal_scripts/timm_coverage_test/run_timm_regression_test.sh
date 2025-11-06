#!/bin/bash

#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

set -e
set -x
THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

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

hardware_type=${5,,}
if [[ -z "${hardware_type}" ]]; then
    echo "ERROR: The input hardware_type must be set, but is not set."
    exit 1
fi

transformers_version=${6}
if [[ -z "${transformers_version}" ]]; then
    echo "ERROR: The input transformers_version must be set, but is not set."
    exit 1
fi

source ${workspace_root_dir}/tools/ci/utils.sh
source ${workspace_root_dir}/tools/ci/install_quark.sh ${python_version} ${workspace_root_dir} ${hardware_type}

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
    echo "HUGGINGFACE_HUB_CACHE in test.sh is: ${HUGGINGFACE_HUB_CACHE}"
    echo "HF_DATASETS_CACHE in test.sh is: ${HF_DATASETS_CACHE}"
    echo "PRETRAINED_MODEL_DIR in test.sh is: ${PRETRAINED_MODEL_DIR}"
    echo "LOCAL_DATA_CACHE in test.sh is: ${LOCAL_DATA_CACHE}"
}

configure_env_vars
conda_env_name="quark_reg_py${python_version//./}_onnxruntime${onnxruntime_version//./}_torch${torch_version//./}_transformers${transformers_version//./}_timm"

cd ${workspace_root_dir}
mkdir -p ${workspace_root_dir}/logs_regression_test

set_conda ${python_version} ${conda_env_name} ${workspace_root_dir} ${onnxruntime_version} ${torch_version} ${hardware_type} ${transformers_version}
install_quark_from_current_src "false" ${workspace_root_dir}

verify_quark_basic_import
clean_quark_torch_extensions_cache
# Need to precompile torch cpp ext to enable parallel testing
# Otherwise, parallel builds torch cpp ext. for each test would fail as they use the same Quark folder
verify_quark_import_with_kernel_build

cd examples/torch/vision/internal_scripts/timm_coverage_test
pip install -r requirements.txt
pip install accelerate

SECONDS=0
log_file=${workspace_root_dir}/logs_regression_test/rlog_timm.log
analyze_log_file=${workspace_root_dir}/logs_regression_test/analyze_timm.log
python to_run_timm_test.py --gpus 0 2>&1|tee ${log_file}
date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}

(
set -o pipefail
python analysis_split.py ${log_file} 2>&1 | ${analyze_log_file}
)
