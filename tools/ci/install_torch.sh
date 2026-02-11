#!/bin/bash

#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

set -e
set -x
THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

install_torch() {
    torch_version=${1}       # e.g., 2.5.1 or 2.6
    accelerator_version=${2}     # e.g., cpu, cuda, rocm
    conda_env_name=${3}      # e.g., quark_reg_py310_onnxruntime1192_torch251 for python 3.10, onnxruntime 1.19.2 and torch 2.5.1
    workspace_root_dir=${4}  # e.g., /root/github/quark

    echo "Installing PyTorch ${torch_version} for ${accelerator_version}..."

    if [[ -n ${workspace_root_dir} && ${workspace_root_dir} != "" ]]; then
        export HOME=${workspace_root_dir}
        source ~/.bashrc
    fi

    if [[ -n ${conda_env_name} && ${conda_env_name} != "" ]]; then
        echo "Activating conda environment ${conda_env_name}..."
        conda activate ${conda_env_name}
    fi

    # Install pytorch before other quark dependencies to make sure the correct variant is selected
    if [[ ${accelerator_version,,} =~ ^rocm-6\.1(\.[0-9]+)? ]]; then
        echo "Installing PyTorch for ROCm"
        if [[ ${torch_version} == "2.5.1" ]]; then
            pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/rocm6.1
        elif [[ ${torch_version} == "2.6.0" ]]; then
            pip install torch~=2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/rocm6.1
        else
            echo "Invalid pytorch version ${torch_version}"
            exit 1
        fi
    elif [[ ${accelerator_version,,} =~ ^rocm-6\.2(\.[0-9]+)? ]]; then
        echo "Installing PyTorch for ROCm"
        if [[ ${torch_version} == "2.5.1" ]]; then
            pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/rocm6.2
        elif [[ ${torch_version} == "2.6.0" ]]; then
            pip install torch~=2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/rocm6.2.4
        elif [[ ${torch_version} == "2.7.1" ]]; then
            pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/rocm6.2.4
        else
            echo "Invalid pytorch version ${torch_version}"
            exit 1
        fi
    elif [[ ${accelerator_version,,} =~ ^rocm-6\.3(\.[0-9]+)? ]]; then
        echo "Installing PyTorch for ROCm"
        if [[ ${torch_version} == "2.6.0" ]]; then
            pip install torch~=2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/rocm6.2.4
        elif [[ ${torch_version} == "2.7.1" ]]; then
            pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/rocm6.3
        else
            echo "Invalid pytorch version ${torch_version}"
            exit 1
        fi
    elif [[ ${accelerator_version,,} =~ ^rocm-6\.4(\.[0-9]+)? ]]; then
        echo "Installing PyTorch for ROCm"
        if [[ ${torch_version} == "2.8.0" ]]; then
            pip install torch~=2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/rocm6.4
        elif [[ ${torch_version} == "2.9.0" ]]; then
            pip install torch~=2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/rocm6.4
        else
            echo "Invalid pytorch version ${torch_version}"
            exit 1
        fi
    elif [[ ${accelerator_version,,} =~ ^cuda-11\.8(\.[0-9]+)? ]]; then
        echo "Installing PyTorch for CUDA"
        if [[ ${torch_version} == "2.5.1" ]]; then
            pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
        elif [[ ${torch_version} == "2.6.0" ]]; then
            pip install torch~=2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
        elif [[ ${torch_version} == "2.7.1" ]]; then
            pip install torch~=2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
        else
            echo "Invalid pytorch version ${torch_version}"
            exit 1
        fi
    elif [[ ${accelerator_version,,} =~ ^cuda-12\.1(\.[0-9]+)? ]]; then
        echo "Installing PyTorch for CUDA"
        if [[ ${torch_version} == "2.5.1" ]]; then
            pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
        elif [[ ${torch_version} == "2.6.0" ]]; then
            pip install torch~=2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu121
        else
            echo "Invalid pytorch version ${torch_version}"
            exit 1
        fi
    elif [[ ${accelerator_version} =~ ^cuda-12.4(\.[0-9]+)? ]]; then
        echo "Installing PyTorch for CUDA"
        if [[ ${torch_version} == "2.5.1" ]]; then
            pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
        elif [[ ${torch_version} == "2.6.0" ]]; then
            pip install torch~=2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
        else
            echo "Invalid pytorch version ${torch_version}"
            exit 1
        fi
    elif [[ ${accelerator_version} =~ ^cuda-12\.6(\.[0-9]+)? ]]; then
        echo "Installing PyTorch for CUDA"
        if [[ ${torch_version} == "2.7.1" ]]; then
            pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
        elif [[ ${torch_version} == "2.8.0" ]]; then
            pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
        elif [[ ${torch_version} == "2.9.0" ]]; then
            pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu126
        else
            echo "Invalid pytorch version ${torch_version}"
            exit 1
        fi
    elif [[ ${accelerator_version} =~ ^cuda-12\.8(\.[0-9]+)? ]]; then
        echo "Installing PyTorch for CUDA"
        if [[ ${torch_version} == "2.7.1" ]]; then
            pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
        elif [[ ${torch_version} == "2.8.0" ]]; then
            pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
        elif [[ ${torch_version} == "2.9.0" ]]; then
            pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
        else
            echo "Invalid pytorch version ${torch_version}"
            exit 1
        fi
    elif [[ ${accelerator_version} =~ ^cuda-13\.0(\.[0-9]+)? ]]; then
        echo "Installing PyTorch for CUDA 13"
        if [[ ${torch_version} == "2.9.0" ]]; then
            pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu130
        else
            echo "Invalid pytorch version ${torch_version}"
            exit 1
        fi
    elif [[ ${accelerator_version} == "cpu" ]]; then
        echo "Installing PyTorch for CPU"
        if [[ ${torch_version} == "2.5.1" ]]; then
            pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
        elif [[ ${torch_version} == "2.6.0" ]]; then
            pip install torch~=2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
        elif [[ ${torch_version} == "2.7.1" ]]; then
            pip install torch~=2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
        elif [[ ${torch_version} == "2.8.0" ]]; then
            pip install torch~=2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
        elif [[ ${torch_version} == "2.9.0" ]]; then
            pip install torch~=2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cpu
        else
            echo "Invalid pytorch version ${torch_version}"
            exit 1
        fi
    else
        echo "Invalid accelerator version ${accelerator_version}"
        exit 1
    fi

}
