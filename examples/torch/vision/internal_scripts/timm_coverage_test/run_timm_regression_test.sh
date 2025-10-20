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

# Common functions needed by the unit test script
source ${workspace_root_dir}/tools/ci/install_quark.sh ${python_version} ${workspace_root_dir} ${hardware_type}
source ${workspace_root_dir}/tools/ci/install_torch.sh

del_torch_in_requirements() {
    find "${workspace_root_dir}" -type f -name "requirements.txt" | while read file; do
        if grep -Eq '^(torch|torchvision)$' "${file}"; then
            echo "Removing lines containing only 'torch' or 'torchvision' from ${file}"
            sed -i -e '/^torch$/d' -e '/^torchvision$/d' "${file}"
        fi
    done
}

verify_envs() {
    echo "HUGGINGFACE_HUB_CACHE in run_vllm_regression_test.sh is: ${HUGGINGFACE_HUB_CACHE}"
    echo "HF_DATASETS_CACHE in run_vllm_regression_test.sh is: ${HF_DATASETS_CACHE}"
    echo "CUDA_VISIBLE_DEVICES in run_vllm_regression_test.sh is: ${CUDA_VISIBLE_DEVICES}"
    echo "PRETRAINED_MODEL_DIR in run_vllm_regression_test.sh is: ${PRETRAINED_MODEL_DIR}"
    echo "IMAGE_DATA_DIR in run_vllm_regression_test.sh is: ${IMAGE_DATA_DIR}"
}

conda_env_name="quark_reg_py${python_version//./}_onnxruntime${onnxruntime_version//./}_torch${torch_version//./}_timm"
verify_envs
cd ${workspace_root_dir}
mkdir -p ${workspace_root_dir}/logs_regression_test
del_torch_in_requirements
set_conda ${python_version} ${conda_env_name} ${workspace_root_dir} ${onnxruntime_version} ${torch_version} ${hardware_type}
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
python to_run_timm_test.py --gpus ${CUDA_VISIBLE_DEVICES} 2>&1|tee ${log_file}
date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}

python analysis_split.py ${log_file}
