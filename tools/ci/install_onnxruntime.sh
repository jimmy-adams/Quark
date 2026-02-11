#!/bin/bash

#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

set -e
set -x
THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

_install_onnxruntime_from_artifactory() {
    onnxruntime_version=${1}    # e.g., 1.22.0
    accelerator_version=${2}          # e.g., cpu, rocm-6.2, rocm-6.2.4
    onnxruntime_flavor=${3}     # e.g., onnxruntime, onnxruntime_rocm
    python_version=${4}         # e.g., 3.12

    # Form Artifactory URL
    base_url="https://xcoartifactory.xilinx.com/artifactory"
    search_url="/api/storage"
    base_part_url="/uai-pip-local/onnxruntime/${accelerator_version}"

    # Check whether wheel exist on destination URL and download it when found
    whlname=$(curl -s "${base_url}${search_url}${base_part_url}" --insecure https://xcoartifactory.xilinx.com | grep -o ${onnxruntime_flavor}'-'${onnxruntime_version}-cp${python_version//./}.*.whl)
    whl_with_url="${base_url}${base_part_url}/${whlname}"
    wget --no-check-certificate ${whl_with_url}
    if [[ "${whlname}" == *".whl" ]]; then
        pip install --trusted-host xcoartifactory.xilinx.com ${whlname}
    fi
}

install_onnxruntime() {
    onnxruntime_version=${1}       # e.g., 1.22.2, 1.21.1, 1.20.1
    accelerator_version=${2}             # e.g., cpu, cuda, rocm
    python_version=${3}            # e.g., 3.11
    conda_env_name=${4}            # e.g., quark_reg_py310_onnxruntime1192_torch251 for python 3.10, onnxruntime 1.19.2 and torch 2.5.1
    workspace_root_dir=${5}        # e.g., /root/github/quark

    echo "Installing ONNX Runtime ${onnxruntime_version}..."

    if [[ -n ${workspace_root_dir} && ${workspace_root_dir} != "" ]]; then
        export HOME=${workspace_root_dir}
        source ~/.bashrc
    fi

    if [[ -n ${conda_env_name} && ${conda_env_name} != "" ]]; then
        echo "Activating conda environment ${conda_env_name}..."
        conda activate ${conda_env_name}
    fi

    if [[ -z ${onnxruntime_version} || ${onnxruntime_version} == "" ]]; then
        echo "ERROR: The input onnxruntime_version must be set, but is not set."
        exit 1
    fi

    if [[ -z ${python_version} || ${python_version} == "" ]]; then
        echo "ERROR: The input python_version must be set, but is not set."
        exit 1
    fi

    # Install onnxruntime before quark to make sure the correct variant is selected
    # We should prefer pypi.org binaries before installing homemade releases
    if [[ ${accelerator_version} == "cpu" ]]; then
        if pip index versions onnxruntime | grep "Available versions\:" | grep -q "${onnxruntime_version}"; then
            echo "Installing ONNXRuntime for CPU from (official) pypi.org"
            pip install --no-cache-dir onnxruntime==${onnxruntime_version}
        else
            echo "Installing ONNXRuntime for CPU from xcoartifactory.xilinx.com"
            _install_onnxruntime_from_artifactory ${onnxruntime_version} cpu onnxruntime ${python_version}
        fi
    elif [[ ${accelerator_version} =~ ^cuda-11.* ]]; then
        echo "Installing ONNXRuntime for CUDA 11.x"
        pip install --no-cache-dir onnxruntime-gpu --extra-index-url https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-11/pypi/simple/
    elif [[ ${accelerator_version} =~ ^cuda-12.* ]]; then
        echo "Installing ONNXRuntime for CUDA 12.X"
        pip install --no-cache-dir onnxruntime-gpu
    elif [[ ${accelerator_version} =~ ^rocm* ]]; then
        echo "Installing ONNXRuntime for ROCM"
        _install_onnxruntime_from_artifactory ${onnxruntime_version} ${accelerator_version} onnxruntime_rocm ${python_version}
    else
        echo "Invalid accelerator version ${accelerator_version}"
        exit 1
    fi
}
