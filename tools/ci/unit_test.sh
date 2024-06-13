#!/bin/bash

[ -n "$1" ] && WKSPACE_ROOT_DIR="$1" || WKSPACE_ROOT_DIR="${SCRIPT_DIR}/../../"
[ -n "$2" ] && COVERAGE=TRUE
cd ${WKSPACE_ROOT_DIR}
# set conda
export HOME=/scratch
conda create -y -n py3.9 python=3.9
conda init
source ~/.bashrc
conda activate py3.9

# Install dependencies
pip install torch==2.3.0+rocm6.0 -f https://download.pytorch.org/whl/torch_stable.html
pip install -r ${WKSPACE_ROOT_DIR}/requirements.txt
pip install -r ${WKSPACE_ROOT_DIR}/test/requirements.txt
pip install setuptools wheel

# Build and install wheel
if [ -n "$COVERAGE" ]; then
    echo "pip install -e ."
    pip install -e .
else
    echo "NIGHTLY=TRUE python setup.py sdist bdist_wheel -d output_whl --python-tag py39"
    NIGHTLY=TRUE python setup.py sdist bdist_wheel -d output_whl --python-tag py39
    pip install output_whl/*.whl
fi

# clear compile path
COMPILE_DIR="/scratch/.cache/torch_extensions/py39_cpu/kernel_ext"
if [ -d "$COMPILE_DIR" ]; then
    echo "clean the compile dir: ${COMPILE_DIR}"
    rm -rf ${COMPILE_DIR}/
fi

# unit test
export HF_HOME="./"
./test/install_requirements.sh
if [ -n "$COVERAGE" ]; then
    echo "Running COVERAGE=$COVERAGE ./test/run_all_test.sh..."
    COVERAGE=$COVERAGE ./test/run_all_test.sh
    run_all_test_exit_code=$?
    rm ./test/htmlcov/.gitignore
else
    echo "Running ./test/run_all_test.sh..."
    ./test/run_all_test.sh
    run_all_test_exit_code=$?
fi

# root
if [ "$(id -u)" -eq 0 ]; then
    chmod -R 777 ${WKSPACE_ROOT_DIR}
fi

echo "exit unit_test.sh with the status of run_all_test.sh: $run_all_test_exit_code"
exit $run_all_test_exit_code
