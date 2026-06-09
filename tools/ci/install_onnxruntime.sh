#!/bin/bash

#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

set -e
THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${THIS_DIR}/utils.sh"
configure_ci_verbose

_install_onnxruntime_from_artifactory() {
    onnxruntime_version=${1}    # e.g., 1.22.0
    accelerator_version=${2}          # e.g., cpu, rocm-6.2, rocm-6.2.4
    onnxruntime_flavor=${3}     # e.g., onnxruntime, onnxruntime_rocm
    python_version=${4}         # e.g., 3.13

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
    onnxruntime_version=${1}       # e.g., 1.22.2, 1.21.1
    accelerator_version=${2}             # e.g., cpu, cuda, rocm
    python_version=${3}            # e.g., 3.13
    conda_env_name=${4}            # e.g., quark_reg_py313_onnxruntime1222_torch2100 for python 3.13, onnxruntime 1.22.2 and torch 2.10.0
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
        pip install --no-cache-dir onnxruntime-gpu==${onnxruntime_version} --extra-index-url https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-11/pypi/simple/
    elif [[ ${accelerator_version} =~ ^cuda-12.* ]]; then
        echo "Installing ONNXRuntime for CUDA 12.x"
        pip install --no-cache-dir onnxruntime-gpu==${onnxruntime_version}
    elif [[ ${accelerator_version} =~ ^cuda-13.* ]]; then
        echo "Installing ONNXRuntime for CUDA 13.x"
        pip install --no-cache-dir onnxruntime-gpu==${onnxruntime_version} --extra-index-url https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-13/pypi/simple/
    elif [[ ${accelerator_version} =~ ^rocm* ]]; then
        # Extract ROCm version (e.g., rocm-7.1 -> 7.1)
        rocm_version=${accelerator_version#rocm-}
        rocm_major=$(echo ${rocm_version} | cut -d. -f1)

        # For ROCm 7.x and above, use CPU ONNXRuntime due to build compatibility issues
        if [[ ${rocm_major} -ge 7 ]]; then
            echo "Installing ONNXRuntime for ROCm ${rocm_version} (using CPU variant due to ROCm 7.x build incompatibilities)"
            if pip index versions onnxruntime | grep "Available versions:" | grep -q "${onnxruntime_version}"; then
                echo "Installing ONNXRuntime for CPU from (official) pypi.org"
                pip install --no-cache-dir onnxruntime==${onnxruntime_version}
            else
                echo "Installing ONNXRuntime for CPU from xcoartifactory.xilinx.com"
                _install_onnxruntime_from_artifactory ${onnxruntime_version} cpu onnxruntime ${python_version}
            fi
        else
            # ROCm 6.x and below: use ROCm-specific variant
            echo "Installing ONNXRuntime for ROCM ${rocm_version}"
            _install_onnxruntime_from_artifactory ${onnxruntime_version} ${accelerator_version} onnxruntime_rocm ${python_version}
        fi
    else
        echo "Invalid accelerator version ${accelerator_version}"
        exit 1
    fi
}
