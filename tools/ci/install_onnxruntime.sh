#!/bin/bash

set -e
set -x
THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

install_onnxruntime() {
    onnxruntime_version=${1}       # e.g., 1.22.0, 1.21.1, 1.20.1
    conda_env_name=${2}            # e.g., quark_reg_py310_onnxruntime1192_torch251 for python 3.10, onnxruntime 1.19.2 and torch 2.5.1
    workspace_root_dir=${3}        # e.g., /root/github/quark

    echo "Installing ONNX Runtime ${onnxruntime_version}..."

    if [[ -n ${workspace_root_dir} && ${workspace_root_dir} != "" ]]; then
        export HOME=${workspace_root_dir}
        source ~/.bashrc
    fi

    if [[ -n ${conda_env_name} && ${conda_env_name} != "" ]]; then
        echo "Activating conda environment ${conda_env_name}..."
        conda activate ${conda_env_name}
    fi

    # Install onnxruntime before quark to make sure the correct variant is selected
    if [[ -n ${onnxruntime_version} && ${onnxruntime_version} != "" ]]; then
        pip install --no-cache-dir onnxruntime==${onnxruntime_version}
    else
        echo "ERROR: The input onnxruntime_version must be set, but is not set."
        exit 1
    fi
}
