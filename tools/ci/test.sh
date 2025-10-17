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

onnxruntime_version=${3}
if [[ -z "${onnxruntime_version}" ]]; then
    echo "ERROR: The input onnxruntime_version must be set, but is not set."
    exit 1
fi

torch_version=${4}
if [[ -z "${torch_version}" ]]; then
    echo "ERROR: The input torch_version must be set, but is not set."
    exit 1
fi

hardware_type=${5,,}
if [[ -z "${hardware_type}" ]]; then
    echo "ERROR: The input hardware_type must be set, but is not set."
    exit 1
fi

path_or_url_to_quark_wheel=${6:-""}
if [[ -z "${path_or_url_to_quark_wheel}" ]]; then
    echo "INFO: The input path_or_url_to_quark_wheel was not set. Local quark repo will be used instead."
fi

# Common functions needed by the unit test script
source ${THIS_DIR}/utils.sh
source ${THIS_DIR}/install_quark.sh ${python_version} ${workspace_root_dir} ${hardware_type}

record_env() {
    log_dir=${1}
    [ ! -d ${log_dir} ] && mkdir -p ${log_dir}
    hostname=$(hostname)
    gcc_version=$(gcc --version | head -n1)
    # cuda_version=$(nvcc --version | grep "Cuda compilation tools")
    # in nightly whl: 0.8.1+787abaf+787abaf, in release whl: 0.8rc4+eb4094f
    # remove the current path from sys.path, otherwise it will import quark from current path.
    quark_version=$(python -c "
try:
    import sys
    sys.path = [p for p in sys.path if p != '']
    import quark
    print(f'{quark.__version__}+{quark.version.git_version}')
except Exception as e:
    print('unknown')
")
    torch_version=$(python -c 'import torch; print(torch.__version__)')
    echo -e "hostname: ${hostname} \ngcc_version: ${gcc_version} \nquark_version: ${quark_version} \ntorch_version: ${torch_version}" >${log_dir}/quant_env.md
    conda env export >>${log_dir}/quant_env.md
    pip freeze >>${log_dir}/quant_env.md
}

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

run_torch_regression() {
    cd ${workspace_root_dir}/examples/torch/language_modeling/llm_ptq/internal_scripts/
    chmod a+x run_regression_testing_export.sh
    HUGGINGFACE_HUB_CACHE=${HUGGINGFACE_HUB_CACHE} HF_DATASETS_CACHE=${HF_DATASETS_CACHE} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} PRETRAINED_MODEL_DIR=${PRETRAINED_MODEL_DIR} WORKSPACE_ROOT_DIR=${workspace_root_dir} ./run_regression_testing_export.sh
    cd ${workspace_root_dir}/examples/torch/vision/internal_scripts/
    chmod a+x run_regression_test.sh
    IMAGE_DATA_DIR="${LOCAL_DATA_CACHE}/Imagenet" WORKSPACE_ROOT_DIR=${workspace_root_dir} ./run_regression_test.sh
    cd ${workspace_root_dir}/examples/torch/diffusers/
    chmod a+x internal_scripts/run_regression.sh
    HUGGINGFACE_HUB_CACHE=${HUGGINGFACE_HUB_CACHE} HF_DATASETS_CACHE=${HF_DATASETS_CACHE} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} WORKSPACE_ROOT_DIR=${workspace_root_dir} internal_scripts/run_regression.sh
}

run_onnx_regression() {
    cd ${workspace_root_dir}/examples/onnx/internal_scripts/
    IMAGE_DATA_DIR="${LOCAL_DATA_CACHE}/Imagenet" WORKSPACE_ROOT_DIR=${workspace_root_dir} ./run_all_onnx_examples_regression.sh
}

summarize_torch_results() {
    cd ${workspace_root_dir}/tools/ci/
    pip install -r requirements.txt
    python analyze_reg_result.py ${workspace_root_dir}/logs_regression_test ${workspace_root_dir}/logs_regression_test golden/llm_MI210_accs.csv golden/vision_MI210_accs.csv golden/diffusers_MI210.csv
}

summarize_onnx_results() {
    cd ${workspace_root_dir}/tools/ci/
    pip install -r requirements.txt
    cp sphinx_reg_result/index_onnx.rst sphinx_reg_result/index.rst
    python analyze_onnx_results.py ${workspace_root_dir}/logs_regression_test ${workspace_root_dir}/logs_regression_test golden/onnx_cnn_MI210_accs.csv
}

turn_results_to_htmls() {
    cd ${workspace_root_dir}/docs
    bash install_requirements.sh
    pip install recommonmark sphinx-markdown-tables sphinx_pdj_theme
    cd ${workspace_root_dir}/tools/ci/
    cp -r ${workspace_root_dir}/logs_regression_test/* ./sphinx_reg_result/
    sphinx-build -M html sphinx_reg_result ./_docs_build/ --show-traceback
}

configure_env_vars
conda_env_name="quark_reg_py${python_version//./}_onnxruntime${onnxruntime_version//./}_torch${torch_version//./}"

# Set-up env for quark with ORT ${onnxruntime_version} and torch ${torch_version}
set_conda ${python_version} ${conda_env_name} ${workspace_root_dir} ${onnxruntime_version} ${torch_version} ${hardware_type}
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

cd ${workspace_root_dir}

verify_quark_basic_import
clean_quark_torch_extensions_cache
# Need to precompile torch cpp ext to enable parallel testing
# Otherwise, parallel builds torch cpp ext. for each test would fail as they use the same Quark folder
verify_quark_import_with_kernel_build
record_env ${workspace_root_dir}/logs_regression_test

if [ -n "${CUDA_VISIBLE_DEVICES}" ]; then
    run_torch_regression
    summarize_torch_results
else
    # cpu cases now run on rocm server, so use the same steps to install conda env. after changed to cpu server, needs to use different conda env.
    run_onnx_regression
    summarize_onnx_results
fi

turn_results_to_htmls
