#!/bin/bash

set_conda(){
    python_version=$1
    export HOME=/scratch
    conda create -y -n quark_reg python=${python_version}
    conda init
    source ~/.bashrc
    conda activate quark_reg
    pip install torch==2.3.0+rocm6.0 -f https://download.pytorch.org/whl/torch_stable.html
    pip install torchvision==0.18.0+rocm6.0 -f https://download.pytorch.org/whl/torch_stable.html
    pip install -r ${WKSPACE_ROOT_DIR}/requirements.txt
    pip install -r ${WKSPACE_ROOT_DIR}/test/requirements.txt
    pip install setuptools wheel
}

verify_envs(){
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    [ -n "$WKSPACE_ROOT_DIR" ] || WKSPACE_ROOT_DIR="${SCRIPT_DIR}/../../"
    [ -n "$BRANCH" ] || BRANCH="main"
    echo "WKSPACE_ROOT_DIR in unit_test.sh is: $WKSPACE_ROOT_DIR"
    echo "COVERAGE in test.sh is: $COVERAGE"
}

clear_compile_path(){
    COMPILE_DIR="/scratch/.cache/torch_extensions/py39_cpu/kernel_ext"
    if [ -d "$COMPILE_DIR" ]; then
        echo "clean the compile dir: ${COMPILE_DIR}"
        rm -rf ${COMPILE_DIR}/
    fi
}

install_quark_from_current_src(){
    cd ${WKSPACE_ROOT_DIR}
    if [ "$COVERAGE"=="TRUE" ]; then
        echo "pip install -e ."
        pip install -e .
    else
        echo "NIGHTLY=TRUE python setup.py sdist bdist_wheel -d output_whl --python-tag py39"
        NIGHTLY=TRUE python setup.py sdist bdist_wheel -d output_whl --python-tag py39
        pip install output_whl/*.whl
    fi
}

unit_test(){
    export HF_HOME="./"
    cd ${WKSPACE_ROOT_DIR}
    ./test/install_requirements.sh
    if [ "$COVERAGE"=="TRUE" ]; then
        echo "Running COVERAGE=$COVERAGE ./test/run_all_test.sh..."
        COVERAGE=$COVERAGE ./test/run_all_test.sh
        run_all_test_exit_code=$?
        rm ./test/htmlcov/.gitignore
    else
        echo "Running ./test/run_all_test.sh..."
        ./test/run_all_test.sh
        run_all_test_exit_code=$?
    fi
}

verify_envs
set_conda 3.9
install_quark_from_current_src
verify_quark
clear_compile_path
unit_test

# docker starts with root permission
if [ "$(id -u)" -eq 0 ]; then
    chmod -R 777 ${WKSPACE_ROOT_DIR}
fi

echo "exit unit_test.sh with the status of run_all_test.sh: $run_all_test_exit_code"
exit $run_all_test_exit_code
