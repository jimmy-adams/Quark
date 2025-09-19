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

branch=${3}
if [[ -z "${branch}" ]]; then
    echo "ERROR: The input branch must be set, but is not set."
    exit 1
fi

hardware_type=${4,,}
if [[ -z "${hardware_type}" ]]; then
    echo "ERROR: The input hardware_type must be set, but is not set."
    exit 1
fi

# Common functions needed by the unit test script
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

del_torch_in_requirements() {
    find "${workspace_root_dir}" -type f -name "requirements.txt" | while read file; do
        if grep -Eq '^(torch|torchvision)$' "${file}"; then
            echo "Removing lines containing only 'torch' or 'torchvision' from ${file}"
            sed -i -e '/^torch$/d' -e '/^torchvision$/d' "${file}"
        fi
    done
}

# TODO: Unify this with set_conda at tools/ci/install_quark.sh
#       What do we need? update golden numbers after updating torch, torchvision and transformers?
set_conda_for_regression() {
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

    export HOME=${workspace_root_dir}
    quark_env_name="quark_reg_py${python_version//./}_onnxruntime1220_torch271"
    conda create --override-channels -c conda-forge -y -n ${quark_env_name} python=${python_version}
    conda init
    source ~/.bashrc
    conda activate ${quark_env_name}

    pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/rocm6.2.4
    pip install onnxruntime==1.22.0
    pip install -r ${workspace_root_dir}/requirements.txt
    pip install -r ${workspace_root_dir}/test/requirements.txt
    pip install setuptools wheel
    pip uninstall -y transformers
    pip install transformers==4.55.1

    # torch ver 2.5.1 test onnx cpu need this package
    conda install --override-channels -c conda-forge -y 'libstdcxx-ng>=12.2.0'
}

verify_envs() {
    echo "HUGGINGFACE_HUB_CACHE in test.sh is: ${HUGGINGFACE_HUB_CACHE}"
    echo "HF_DATASETS_CACHE in test.sh is: ${HF_DATASETS_CACHE}"
    echo "CUDA_VISIBLE_DEVICES in test.sh is: ${CUDA_VISIBLE_DEVICES}"
    echo "PRETRAINED_MODEL_DIR in test.sh is: ${PRETRAINED_MODEL_DIR}"
    echo "IMAGE_DATA_DIR in test.sh is: ${IMAGE_DATA_DIR}"
    echo "DEVICE in test.sh is: ${DEVICE}"
    echo "TEST_FROM_SOURCE in test.sh is: ${TEST_FROM_SOURCE}"
}

run_torch_regression() {
    cd ${workspace_root_dir}/examples/torch/language_modeling/llm_ptq/internal_scripts/
    chmod a+x run_regression_testing_export.sh
    HUGGINGFACE_HUB_CACHE=${HUGGINGFACE_HUB_CACHE} HF_DATASETS_CACHE=${HF_DATASETS_CACHE} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} PRETRAINED_MODEL_DIR=${PRETRAINED_MODEL_DIR} WORKSPACE_ROOT_DIR=${workspace_root_dir} ./run_regression_testing_export.sh
    cd ${workspace_root_dir}/examples/torch/vision/internal_scripts/
    chmod a+x run_regression_test.sh
    IMAGE_DATA_DIR=${IMAGE_DATA_DIR} WORKSPACE_ROOT_DIR=${workspace_root_dir} ./run_regression_test.sh
    cd ${workspace_root_dir}/examples/torch/diffusers/
    chmod a+x internal_scripts/run_regression.sh
    HUGGINGFACE_HUB_CACHE=${HUGGINGFACE_HUB_CACHE} HF_DATASETS_CACHE=${HF_DATASETS_CACHE} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} WORKSPACE_ROOT_DIR=${workspace_root_dir} internal_scripts/run_regression.sh
}

run_onnx_regression() {
    cd ${workspace_root_dir}/examples/onnx/internal_scripts/
    IMAGE_DATA_DIR=${IMAGE_DATA_DIR} WORKSPACE_ROOT_DIR=${workspace_root_dir} ./run_all_onnx_examples_regression.sh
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
    python analyze_onnx_results.py ${workspace_root_dir}/logs_regression_test ${workspace_root_dir}/logs_regression_test golden/onnx_llm_MI210_accs.csv golden/onnx_cnn_MI210_accs.csv
}

turn_results_to_htmls() {
    cd ${workspace_root_dir}/docs
    bash install_requirements.sh
    pip install recommonmark sphinx-markdown-tables sphinx_pdj_theme
    cd ${workspace_root_dir}/tools/ci/
    cp -r ${workspace_root_dir}/logs_regression_test/* ./sphinx_reg_result/
    sphinx-build -M html sphinx_reg_result ./_docs_build/ --show-traceback
}

verify_envs
cd ${workspace_root_dir}
del_torch_in_requirements
set_conda_for_regression ${python_version} ${workspace_root_dir}
if [[ -n "${TEST_FROM_SOURCE}" && ("${TEST_FROM_SOURCE}" == "1" || "${TEST_FROM_SOURCE,,}" == "true" || "${TEST_FROM_SOURCE,,}" == "yes") ]]; then
    install_quark_from_current_src "false" ${workspace_root_dir}
else
    install_quark_from_artifactory amd-quark ${branch}
fi

# One could not print(quark.__version__) when there is a folder named "quark" under ${workspace_root_dir}
if [[ -d "${workspace_root_dir}/quark" ]]; then
    parent_dir="$(dirname "${workspace_root_dir}")"
    echo "Found 'quark' directory under '${workspace_root_dir}', changing to parent directory: ${parent_dir}"
    cd "${parent_dir}" || {
        echo "ERROR: Failed to cd into '${parent_dir}'."
        exit 1
    }
    echo "Changed directory to: $(pwd)"
fi

verify_quark_basic_import
clean_quark_torch_extensions_cache
# Need to precompile torch cpp ext to enable parallel testing
# Otherwise, parallel builds torch cpp ext. for each test would fail as they use the same Quark folder
verify_quark_import_with_kernel_build
record_env ${workspace_root_dir}/logs_regression_test

if [ "${DEVICE}" == "gpu" ]; then
    run_torch_regression
    summarize_torch_results
fi

if [ "${DEVICE}" == "cpu" ]; then
    # cpu cases now run on rocm server, so use the same steps to install conda env. after changed to cpu server, needs to use different conda env.
    run_onnx_regression
    summarize_onnx_results
fi
turn_results_to_htmls
