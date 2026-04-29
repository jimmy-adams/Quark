#!/bin/bash

#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

set -e
_THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${_THIS_DIR}/utils.sh"
configure_ci_verbose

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

github_run_number=${3}
if [[ -z "${github_run_number}" ]]; then
    echo "ERROR: The input github_run_number must be set, but is not set."
    exit 1
fi


accelerator_version=${4}
if [[ -z "${accelerator_version}" ]]; then
    echo "ERROR: The input accelerator_version must be set, but is not set."
    exit 1
fi

onnxruntime_version=${5}
if [[ -z "${onnxruntime_version}" ]]; then
    echo "ERROR: The input onnxruntime_version must be set, but is not set."
    exit 1
fi

torch_version=${6}
if [[ -z "${torch_version}" ]]; then
    echo "ERROR: The input torch_version must be set, but is not set."
    exit 1
fi

transformers_version=${7}
if [[ -z "${transformers_version}" ]]; then
    echo "ERROR: The input transformers_version must be set, but is not set."
    exit 1
fi

# Install Coverity requirements
# Assuming this script is executed as root
apt --allow-unauthenticated update || true
apt install -y bind9-host

cd ${workspace_root_dir}
export TORCH_EXTENSIONS_DIR=/tmp/torch_extensions_${github_run_number}
mkdir -p ${TORCH_EXTENSIONS_DIR}
chmod 777 ${TORCH_EXTENSIONS_DIR}
/tools/batonroot/coverity/2024.9.1/bin/cov-configure --template \
                                                     --compiler clang++-17 \
                                                     --comptype gcc \
                                                     --version 17.0.6 \
                                                     --config /proj/coverity/vai_builds/coverity_config_quark_cpp.xml \
                                                     --force
/tools/batonroot/coverity/2024.9.1/bin/cov-configure --template \
                                                     --compiler g++ \
                                                     --comptype g++ \
                                                     --config /proj/coverity/vai_builds/coverity_config_quark_cpp.xml \
                                                     --force
/tools/batonroot/coverity/2024.9.1/bin/cov-build --config /proj/coverity/vai_builds/coverity_config_quark_cpp.xml \
                                                 --dir /proj/coverity/vai_builds/idir_quark_cpp_${github_run_number} \
                                                 bash -c "source ${workspace_root_dir}/tools/ci/coverity_install_quark.sh ${python_version} ${workspace_root_dir} ${github_run_number} ${accelerator_version} ${onnxruntime_version} ${torch_version} ${transformers_version} && COVERITY_UNSUPPORTED=1 python -c 'import quark.torch.kernel; import quark.onnx.operators.custom_ops'"
chmod -R 777 /proj/coverity/vai_builds/idir_quark_${github_run_number}
/tools/batonroot/coverity/2024.9.1/bin/cov-analyze --dir /proj/coverity/vai_builds/idir_quark_cpp_${github_run_number} \
                                                   -j 4 \
                                                   --all
ls -l /proj/aiebuilds/IPU/Coverity/auth-key1.txt
/tools/batonroot/coverity/2024.9.1/bin/cov-commit-defects --dir /proj/coverity/vai_builds/idir_quark_cpp_${github_run_number} \
                                                          --host xsjcoverity02.xilinx.com \
                                                          --dataport 9090 \
                                                          --auth-key-file /proj/aiebuilds/IPU/Coverity/z1aieinfra/auth-key2.txt \
                                                          --stream quark_cpp \
                                                          --description quark_cpp_coverity_${github_run_number}
