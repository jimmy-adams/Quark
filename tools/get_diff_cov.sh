#!/bin/bash

# Usage Examples:
# to run all torch cases:
# ./get_diff_cov.sh test_for_torch
# to run all onnx cases:
# ./get_diff_cov.sh test_for_onnx
# to run all torch and onnx cases:
# ./get_diff_cov.sh
# to run all cases in a single file:
# ./get_diff_cov.sh test_for_torch/test_lsq_FakeQuantize.py
# to run a single case:
# ./get_diff_cov.sh test_for_torch/test_lsq_FakeQuantize.py::test_lsq_FakeQuantize

# kindly reminder: please make sure your current env can run quark, refer to the 'Installation Guide' part in docs/source/install.rst.

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd ${SCRIPT_DIR}/../
test_cases=$1
pip uninstall quark -y
pip install -e .
pip install -r requirements.txt
cd test
if [ -f ".coverage" ]; then
    # if you want to get combined coverage rate in several envs, please do not remove this file '.coverage'
    rm .coverage
fi
./install_requirements.sh
export HF_HOME="./"
pytest -s --cov-config=setup.cfg --cov=../quark/ $test_cases

pip install coverage diff-cover
coverage xml
if [ -d "diff_cov_result" ]; then
    rm -rf diff_cov_result
fi
mkdir diff_cov_result
if [ -f coverage.xml ]; then
    # diff-cover needs to compare with a target branch.
    # For example, if your branch will be merged into main, then the target branch is main:
    diff-cover --compare-branch remotes/origin/main --html-report diff_cov_result/index.html coverage.xml
    sed -n 's/.*<li><b>Coverage<\/b>: \([0-9]\+%\)<\/li>.*/\1/p' diff_cov_result/index.html
fi
# if you need to view the diff-cover report in your local env, please open this file in a browser：test/diff_cov_result/index.html
