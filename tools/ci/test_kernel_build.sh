#!/bin/bash

#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/utils.sh"
configure_ci_verbose

workspace_root_dir=${1}
conda_env_name=${2}
python_version=${3}
onnxruntime_version=${4}
torch_version=${5}
accelerator_version=${6}
transformers_version=${7}
extension_subdir=${8}

echo "--------------------------------"
echo "Username: $(whoami)"
echo "HERE: ${HERE}"
echo "workspace_root_dir: ${workspace_root_dir}"
echo "conda_env_name: ${conda_env_name}"
echo "python_version: ${python_version}"
echo "onnxruntime_version: ${onnxruntime_version}"
echo "torch_version: ${torch_version}"
echo "accelerator_version: ${accelerator_version}"
echo "transformers_version: ${transformers_version}"
echo "extension_subdir: ${extension_subdir}"
echo "--------------------------------"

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

if [[ -z "${accelerator_version}" ]]; then
    echo "ERROR: The INPUT accelerator_version must be set, but is not set."
    exit 1
fi
if [[ -z "${transformers_version}" ]]; then
    echo "ERROR: The INPUT transformers_version must be set, but is not set."
    exit 1
fi

# Common functions needed by the script
source ${HERE}/install_quark.sh ${python_version} ${workspace_root_dir} ${accelerator_version}

# TODO: remove before merging
apt update && apt install -y file

find_precompiled_setuptools_ext() {
    local module="${1}"
    python -c "import importlib, pathlib; from quark.common import torch_cpp_ext; m = importlib.import_module('${module}'); p = pathlib.Path(*'${module}'.split('.')); r = torch_cpp_ext.find_setuptools_extension(pathlib.Path(m.__file__).parent, p); print(r or '')" 2>/dev/null
}

check_kernel_binaries() {
    local detected_extension_subdir=${extension_subdir}
    if [[ -z "${detected_extension_subdir}" ]]; then
        echo "extension_subdir not provided, auto-detecting..."
        detected_extension_subdir=$(detect_pytorch_extension_subdir)
        if [[ -z "${detected_extension_subdir}" ]]; then
            echo "ERROR: Failed to detect Pytorch's extension_subdir"
            exit 1
        fi
        echo "Auto-detected extension_subdir: ${detected_extension_subdir}"
    else
        echo "Using provided extension_subdir: ${detected_extension_subdir}"
    fi
    # Uncomment to list the contents of the torch_extensions directory
    echo "Listing the contents of ${HOME}/.cache/torch_extensions/..."
    # ls -R ${HOME}/.cache/torch_extensions/

    kernel_ext_dir="${HOME}/.cache/torch_extensions/${detected_extension_subdir}/kernel_ext"
    hw_emulation_stable_abi_dir="${HOME}/.cache/torch_extensions/${detected_extension_subdir}/quark_hw_emulation_stable_abi"
    libcustom_ops_dir="${HOME}/.cache/torch_extensions/${detected_extension_subdir}/custom_ops"
    libcustom_ops_torch_legacy_dir="${HOME}/.cache/torch_extensions/${detected_extension_subdir}/custom_ops_torch_legacy"
    custom_ops_stable_abi_dir="${HOME}/.cache/torch_extensions/${detected_extension_subdir}/quark_custom_ops_stable_abi"

    supports_stable_abi=$(python -c "from quark.common.utils.torch_utils import torch_supports_stable_abi; print(torch_supports_stable_abi())")
    echo "PyTorch supports stable-ABI custom ops: ${supports_stable_abi}"

    hw_emulation_setuptools_ext=$(find_precompiled_setuptools_ext "quark.torch.kernel.hw_emulation")
    if [[ -n "${hw_emulation_setuptools_ext}" ]]; then
        echo "found hw_emulation setuptools _C extension at ${hw_emulation_setuptools_ext}"
    elif [[ -f "${hw_emulation_stable_abi_dir}/quark_hw_emulation_stable_abi.so" ]]; then
        echo "found quark_hw_emulation_stable_abi.so at ${hw_emulation_stable_abi_dir}"
    elif [[ -f "${kernel_ext_dir}/kernel_ext.so" ]]; then
        echo "found kernel_ext.so at ${kernel_ext_dir}"
    else
        echo "NOT found pre-compiled setuptools _C extension, ${hw_emulation_stable_abi_dir}/quark_hw_emulation_stable_abi.so, nor ${kernel_ext_dir}/kernel_ext.so"
        exit 1
    fi
    if [[ "${supports_stable_abi}" == "True" ]]; then
        custom_ops_setuptools_ext=$(find_precompiled_setuptools_ext "quark.onnx.operators.custom_ops")
        if [[ -n "${custom_ops_setuptools_ext}" ]]; then
            echo "found custom_ops setuptools _C extension at ${custom_ops_setuptools_ext}"
        else
            stable_abi_lib=$(ls "${custom_ops_stable_abi_dir}"/quark_custom_ops_stable_abi.* 2>/dev/null | head -1)
            if [[ -z "${stable_abi_lib}" ]]; then
                echo "NOT found pre-compiled setuptools _C extension nor stable-ABI JIT artifact at ${custom_ops_stable_abi_dir}"
                exit 1
            fi
            file -E "${stable_abi_lib}" && echo "found stable-ABI custom ops JIT artifact at ${stable_abi_lib}"
        fi

        # Test-only artifact — must NOT exist after a bare ``import quark.onnx``.
        if [[ -f "${libcustom_ops_torch_legacy_dir}/libcustom_ops_torch_legacy.so" ]]; then
            echo "UNEXPECTED libcustom_ops_torch_legacy.so present after import-time build"
            exit 1
        fi
    else
        if [[ ! -f "${libcustom_ops_dir}/libcustom_ops.so" ]]; then
            echo "NOT found libcustom_ops.so at ${libcustom_ops_dir}"
            exit 1
        fi
        echo "found libcustom_ops.so at ${libcustom_ops_dir}"
        if nvidia-smi &> /dev/null || rocm-smi &> /dev/null; then
            if [[ ! -f "${libcustom_ops_dir}/libcustom_ops_gpu.so" ]]; then
                echo "NOT found libcustom_ops_gpu.so at ${libcustom_ops_dir}"
                exit 1
            fi
            echo "found libcustom_ops_gpu.so at ${libcustom_ops_dir}"
        fi
    fi
    echo "Quark's kernel build succeeded"
}

# Set-up env for quark
set_conda ${python_version} ${conda_env_name} ${workspace_root_dir} ${onnxruntime_version} ${torch_version} ${accelerator_version} ${transformers_version} "activate"
install_quark_from_current_src "false" ${workspace_root_dir}
verify_quark_basic_import
clean_quark_torch_extensions_cache
verify_quark_import_with_kernel_build
check_kernel_binaries
