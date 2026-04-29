#!/bin/bash

#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

set -e
THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${THIS_DIR}/utils.sh"
configure_ci_verbose

CONDA_DIR="/opt/conda"

onnxruntime_version=${1}
if [[ -z "${onnxruntime_version}" ]]; then
    echo "ERROR: The input onnxruntime_version must be set, but is not set."
    exit 1
fi

python_version=${2}
if [[ -z "${python_version}" ]]; then
    echo "ERROR: The input python_version must be set, but is not set."
    exit 1
fi

accelerator_version=${3,,}
if [[ -z "${accelerator_version}" ]]; then
    echo "ERROR: The input accelerator_version must be set, but is not set."
    exit 1
fi

workspace_root_dir=${4}
if [[ -z "${workspace_root_dir}" ]]; then
    echo "ERROR: The input workspace_root_dir must be set, but is not set."
    exit 1
fi

setup_ubuntu() {
    DEBIAN_FRONTEND=noninteractive
    apt-get update && apt-get install -y build-essential
    wget --version || ( apt-get install -y wget )
    git --version || ( apt-get install -y git )
}

install_miniforge() {
    workspace_root_dir=${1}   # e.g., /root/github/quark

    cd ${workspace_root_dir}
    wget --quiet https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    bash ./Miniforge3-Linux-x86_64.sh -b -p ${CONDA_DIR}
    rm ./Miniforge3-Linux-x86_64.sh
    ${CONDA_DIR}/bin/conda clean -afy
    export PATH=${CONDA_DIR}/bin:$PATH
    ln -s ${CONDA_DIR}/etc/profile.d/conda.sh /etc/profile.d/conda.sh
    conda init bash
    source ~/.bashrc
}

create_conda_env() {
    conda_env_name=${1}      # e.g., quark_ort_py313
    python_version=${2}      # e.g., 3.13

    conda create -y --override-channels -c conda-forge -n ${conda_env_name} python=${python_version}
    source ${CONDA_DIR}/bin/activate ${conda_env_name}
}

build_onnxruntime_wheel() {
    onnxruntime_version=${1}  # A GIT branch, commit or tag with the appropriate version. E.g., v1.22.0
    accelerator_version=${2}        # e.g., cpu, cuda-11.8, rocm-6.2
    workspace_root_dir=${3}   # e.g., /root/github/quark
    conda_env_name=${4}       # e.g., quark_ort_py310

    _ONNXRUNTIME_REPO=https://github.com/microsoft/onnxruntime.git

    if [[ -n ${conda_env_name} ]]; then
        echo "Activating conda environment: ${conda_env_name}"
        source ${CONDA_DIR}/bin/activate ${conda_env_name}
    fi

    # From onnxruntime/dockerfiles/scripts/install_common_deps.sh
    pip install numpy
    pip install packaging build setuptools wheel>0.35.1

    cd ${workspace_root_dir}
    pip install 'cmake<4.0'  # TODO: Not sure if needed, but ONNX Runtime always complain about older CMake versions
    git clone --single-branch --branch ${onnxruntime_version} --recursive ${_ONNXRUNTIME_REPO}
    sed -i 's/be8be39fdbc6e60e94fa7870b280707069b5b81a/32b145f525a8308d7ab1c09388b2e288312d8eba/g' ${workspace_root_dir}/onnxruntime/cmake/deps.txt  # TODO: Known issue on ONNX Runtime 1.20.1
    sed -i 's/5ea4d05e62d7f954a46b3213f9b2535bdd866803/51982be81bbe52572b54180454df11a3ece9a934/g' ${workspace_root_dir}/onnxruntime/cmake/deps.txt  # TODO: Known issue on ONNX Runtime 1.22.0

    # bash ./onnxruntime/dockerfiles/scripts/install_common_deps.sh
    cd onnxruntime
    if [[ ${accelerator_version} =~ ^rocm* ]]; then
        bash ./build.sh \
            --allow_running_as_root \
            --config Release \
            --build_wheel \
            --update \
            --build \
            --parallel \
            --skip_tests \
            --cmake_extra_defines ONNXRUNTIME_VERSION=$(cat ./VERSION_NUMBER) \
            --use_rocm \
            --rocm_home=/opt/rocm  # TODO: May not be true for different Docker Images
    elif [[ ${accelerator_version} == "cpu" ]]; then
        bash ./build.sh \
            --allow_running_as_root \
            --config Release \
            --build_wheel \
            --update \
            --build \
            --parallel \
            --skip_tests \
            --cmake_extra_defines ONNXRUNTIME_VERSION=$(cat ./VERSION_NUMBER)
    fi

    # ${workspace_root_dir} is assumed to be available outside any docker container building this wheel
    cp -v build/Linux/Release/dist/*.whl ${workspace_root_dir}/
}

conda_env_name=quark_ort${onnxruntime_version//./}_py${python_version//./}

setup_ubuntu

# TODO: ./onnxruntime/dockerfiles/scripts/install_common_deps.sh  installs conda already
install_miniforge ${workspace_root_dir}
create_conda_env ${conda_env_name} ${python_version}
build_onnxruntime_wheel ${onnxruntime_version} ${accelerator_version} ${workspace_root_dir} ${conda_env_name}
