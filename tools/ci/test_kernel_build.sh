#!/bin/bash

#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

set -e
set -x

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

workspace_root_dir=${1}
conda_env_name=${2}
python_version=${3}
onnxruntime_version=${4}
torch_version=${5}
extension_subdir=${6}
hardware_type=${7}
transformers_version=${8}

if [[ -z "${workspace_root_dir}" ]]; then
    echo "ERROR: The INPUT workspace_root_dir must be set, but is not set."
    exit 1
fi

if [[ -z "${conda_env_name}" ]]; then
    echo "ERROR: The INPUT conda_env_name must be set, but is not set."
    exit 1
fi

if [[ -z "${python_version}" ]]; then
    echo "ERROR: The INPUT python_version must be set, but is not set."
    exit 1
fi

if [[ -z "${extension_subdir}" ]]; then
    echo "ERROR: The INPUT extension_subdir must be set, but is not set."
    exit 1
fi
if [[ -z "${hardware_type}" ]]; then
    echo "ERROR: The INPUT hardware_type must be set, but is not set."
    exit 1
fi
if [[ -z "${transformers_version}" ]]; then
    echo "ERROR: The INPUT transformers_version must be set, but is not set."
    exit 1
fi

# Common functions needed by the script
source ${HERE}/install_quark.sh ${python_version} ${workspace_root_dir} ${hardware_type}

check_kernel_binaries() {
    kernel_ext_dir="${HOME}/.cache/torch_extensions/${extension_subdir}/kernel_ext"
    libcustom_ops_dir="${HOME}/.cache/torch_extensions/${extension_subdir}/custom_ops"
    file -E ${kernel_ext_dir}/kernel_ext.so && echo "found kernel_ext.so at ${kernel_ext_dir}" || ( echo "NOT found kernel_ext.so at ${kernel_ext_dir}" && exit 1 )
    file -E ${libcustom_ops_dir}/libcustom_ops.so && echo "found libcustom_ops.so at ${libcustom_ops_dir}" || ( echo "NOT found libcustom_ops.so at ${libcustom_ops_dir}" && exit 1 )
    file -E ${libcustom_ops_dir}/libcustom_ops_gpu.so && echo "found libcustom_ops_gpu.so at ${libcustom_ops_dir}" || ( echo "NOT found libcustom_ops_gpu.so at ${libcustom_ops_dir}" && exit 1 )
    echo "Quark's kernel build succeeded"
}

# Set-up env for quark
set_conda ${python_version} ${conda_env_name} ${workspace_root_dir} ${onnxruntime_version} ${torch_version} ${hardware_type} ${transformers_version} "activate"
install_quark_from_current_src "false" ${workspace_root_dir}
verify_quark_basic_import
clean_quark_torch_extensions_cache
verify_quark_import_with_kernel_build
check_kernel_binaries ${extension_subdir}
