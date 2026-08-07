#!/bin/bash

#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

set -e
THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${THIS_DIR}/ci/utils.sh"
configure_ci_verbose

# This script compare current branch code-coverage with if a user specified branch
# If you need to view the diff-cover report in your local env, please open this file in a browser：test/diff_cov_result/index.html

# Usage Examples (running from Quark repo root dir):
# to run all torch cases:
# ./generate_code_coverage_diff_report.sh /path/to/workspace 3.11 1.19.0 2.5.1 cpu remotes/origin/main test/test_for_torch
# to run all quark contrib cases:
# ./generate_code_coverage_diff_report.sh /path/to/workspace 3.11 1.19.0 2.5.1 cpu remotes/origin/main test/test_for_torch
# to run all onnx cases:
# ./generate_code_coverage_diff_report.sh /path/to/workspace 3.11 1.19.0 2.5.1 cpu remotes/origin/main test/test_for_onnx
# to run your-component-name contrib cases:
# ./generate_code_coverage_diff_report.sh /path/to/workspace 3.11 1.19.0 2.5.1 cpu remotes/origin/main quark/contrib/your-component-name/test
# to run all torch and onnx cases and contrib cases:
# ./generate_code_coverage_diff_report.sh /path/to/workspace 3.11 1.19.0 2.5.1 cpu remotes/origin/main
# to run all cases in a single file:
# ./generate_code_coverage_diff_report.sh /path/to/workspace 3.11 1.19.0 2.5.1 cpu remotes/origin/main test/test_for_torch/test_lsq_FakeQuantize.py
# to run a single case:
# ./generate_code_coverage_diff_report.sh /path/to/workspace 3.11 1.19.0 2.5.1 cpu remotes/origin/main test/test_for_torch/test_lsq_FakeQuantize.py::test_lsq_FakeQuantize

workspace_root_dir=${1}
if [[ -z "${workspace_root_dir}" ]]; then
    echo "ERROR: The input workspace_root_dir must be set, but is not set."
    exit 1
fi
python_version=${2}
if [[ -z "${python_version}" ]]; then
    echo "ERROR: The input python_version must be set, but is not set."
    exit 1
fi
onnxruntime_version=${3}
if [[ -z "${onnxruntime_version}" ]]; then
    echo "ERROR: The input onnxruntime_version must be set, but is not set."
    exit 1
fi
torch_version=${4}
if [[ -z "${torch_version}" ]]; then
    echo "ERROR: The input torch_version must be set, but is not set."
    exit 1
fi
transformers_version=${5}
if [[ -z "${transformers_version}" ]]; then
    echo "ERROR: The input transformers_version must be set, but is not set."
    exit 1
fi
accelerator_version=${6,,}
if [[ -z "${accelerator_version}" ]]; then
    echo "ERROR: The input accelerator_version must be set, but is not set."
    exit 1
fi
branch=${7,,}
if [[ -z "${branch}" ]]; then
    echo "ERROR: The input branch must be set, but it is not set."
    exit 1
fi
test_cases=${8}
if [[ -z "${test_cases}" ]]; then
    echo "WARNING: The input test_cases was not set, all tests within ${workspace_root_dir}."
    # Add Contrib tests to pytest check
    CONTRIB_TESTS_FOLDER=""
    for subfolder in ${THIS_DIR}/../quark/contrib/*/; do
        if [[ -d "$subfolder" && -d "$subfolder/test" ]]; then
            CONTRIB_TESTS_FOLDER+="$(realpath $subfolder/test) "
        fi
    done
    test_cases="${workspace_root_dir}/test/test_for_torch ${workspace_root_dir}/test/test_for_onnx ${CONTRIB_TESTS_FOLDER}"
fi

# Common functions needed by the unit test script
source ${THIS_DIR}/ci/utils.sh
source ${THIS_DIR}/ci/install_quark.sh ${python_version} ${workspace_root_dir} ${accelerator_version}

# Configure conda environment
conda_env_name="quark_reg_py${python_version//./}_onnxruntime${onnxruntime_version//./}_torch${torch_version//./}"
set_conda ${python_version} ${conda_env_name} ${workspace_root_dir} ${onnxruntime_version} ${torch_version} ${accelerator_version} ${transformers_version} "create"

# TODO: Remove explicit brevitas install, and add it back to `test/requirements.txt` once https://github.com/Xilinx/brevitas/pull/1563 is released.
pip install --no-cache-dir --no-deps brevitas
pip install -r ${workspace_root_dir}/test/requirements.txt
pip install transformers==${transformers_version}
install_quark_from_current_src "true" ${workspace_root_dir}
pip install coverage diff-cover

# Docker environments need the current path added to git safe.dir, otherwise cannot use 'diff-cover' to compare with main branch.
cd ${workspace_root_dir}
if ! git config --local --get-all safe.directory | grep -q "^${workspace_root_dir}$"; then
    git config --local --add safe.directory ${workspace_root_dir}
fi

if [ -f "test/.coverage" ]; then
    # if you want to get combined coverage rate in several envs, please do not remove this file '.coverage'
    rm test/.coverage
fi

# Run unit tests on the selected quark components and produce code coverage report.
export HF_HOME="./"
pytest -s --cov=quark/ ${cd} test/
coverage xml
if [ -d "diff_cov_result" ]; then
    rm -rf diff_cov_result
fi
mkdir diff_cov_result
if [ -f coverage.xml ]; then
    # diff-cover needs to compare with a target branch.
    # For example, if your branch will be merged into main, then the target branch is main:
    echo "#### the diff coverage rate with ${branch} is: ####"
    diff-cover --compare-branch ${branch} --html-report diff_cov_result/index.html coverage.xml
    sed -n 's/.*<li><b>Coverage<\/b>: \([0-9]\+%\)<\/li>.*/\1/p' diff_cov_result/index.html
fi
