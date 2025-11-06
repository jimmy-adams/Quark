#!/bin/bash

#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

set -e
set -x
THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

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

onnxruntime_version="1.22.2"
torch_version="2.9.0"
transformers_version="4.55.4"  # Policy: Use chosen stable version for coverity scans

source ${THIS_DIR}/install_quark.sh ${python_version} ${workspace_root_dir} cpu

run_quark_for_coverity(){
    # set_conda <python_version> <conda_env_name> <workspace_root_dir> <onnxruntime_version> <torch_version> <hardware_type> <transformers_version>
    conda_env_name="quark_reg_py${python_version//./}_onnxruntime${onnxruntime_version//./}_torch${torch_version//./}_transformers${transformers_version//./}"
    set_conda ${python_version} ${conda_env_name} ${workspace_root_dir} ${onnxruntime_version} ${torch_version} cpu ${transformers_version}
    install_quark_from_current_src "true"
    verify_quark_basic_import
    clean_quark_torch_extensions_cache
}

COVERITY_UNSUPPORTED=1 run_quark_for_coverity
