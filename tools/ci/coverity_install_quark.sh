#!/bin/bash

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

source ${THIS_DIR}/install_quark.sh ${python_version} ${workspace_root_dir}

run_quark_for_coverity(){
    set_conda ${python_version} quark_reg_ort192 ${workspace_root_dir}
    install_requirements 1.19.2 ${workspace_root_dir}
    install_quark_from_current_src "true"
    verify_quark_basic_import
    clean_quark_torch_extensions_cache
}

COVERITY_UNSUPPORTED=1 run_quark_for_coverity
