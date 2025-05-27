#!/bin/bash

set -e
set -x
THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

install_torch() {
    torch_version=${1}       # e.g., 2.5.1 or 2.6
    echo "Installing PyTorch ${torch_version}..."  # This assumes conda is already activated

    if [[ ${torch_version} == "2.5.1" ]]; then
        pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/rocm6.2
    elif [[ ${torch_version} == "2.6.0" ]]; then
        pip install torch~=2.6.0 torchvision --index-url https://download.pytorch.org/whl/rocm6.2.4
    else
        echo "Invalid pytorch version ${torch_version}"
        exit 1
    fi
}
