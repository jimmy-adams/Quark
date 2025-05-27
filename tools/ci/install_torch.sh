#!/bin/bash

set -e
set -x
THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

install_torch() {
    conda_env_name=${1}      # e.g., quark_reg_py310_onnxruntime1192_torch251 for python 3.10, onnxruntime 1.19.2 and torch 2.5.1
    torch_version=${2}       # e.g., 2.5.1 or 2.6
    workspace_root_dir=${3}  # e.g., /root/github/quark

    export HOME=${workspace_root_dir}
    source ~/.bashrc
    conda activate ${conda_env_name}
    echo "Installing PyTorch ${torch_version} on conda environment ${conda_env_name}..."

    # Install pytorch and onnxruntime before other quark dependencies to make sure the correct variant is selected
    if [[ ${torch_version} == "2.5.1" ]]; then
        pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/rocm6.2
    elif [[ ${torch_version} == "2.6.0" ]]; then
        pip install torch~=2.6.0 torchvision --index-url https://download.pytorch.org/whl/rocm6.2.4
    else
        echo "Invalid pytorch version ${torch_version}"
        exit 1
    fi
}
