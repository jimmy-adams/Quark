#!/bin/bash
set -e
set_conda(){
    python_version=$1
    export HOME=${WKSPACE_ROOT_DIR}
    conda create -y -n quark_reg_ort17 python=${python_version}
    if [[ "$TEST_TARGET" == "onnx" || "$TEST_TARGET" == "all" ]]; then
        conda create -y -n quark_reg_ort18 python=${python_version}
        conda create -y -n quark_reg_ort19 python=${python_version}
    fi
    conda init
    source ~/.bashrc
    conda activate quark_reg_ort17
    install_requirements
    pip install onnxruntime==1.17.0
    if [[ "$TEST_TARGET" == "onnx" || "$TEST_TARGET" == "all" ]]; then
        conda activate quark_reg_ort18
        install_requirements
        pip install onnxruntime==1.18.0
        conda activate quark_reg_ort19
        install_requirements
        pip install onnxruntime==1.19.0
    fi
}

install_requirements(){
    pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/rocm6.2
    pip install -r ${WKSPACE_ROOT_DIR}/requirements.txt
    pip install -r ${WKSPACE_ROOT_DIR}/test/requirements.txt
    pip install setuptools wheel
    install_quark_from_current_src
}
verify_envs(){
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    [ -n "$WKSPACE_ROOT_DIR" ] || WKSPACE_ROOT_DIR="${SCRIPT_DIR}/../../"
    [ -n "$BRANCH" ] || BRANCH="main"
    [ -n "$TEST_TARGET" ] || TEST_TARGET="all"
    echo "WKSPACE_ROOT_DIR in unit_test.sh is: $WKSPACE_ROOT_DIR"
    echo "COVERAGE in unit_test.sh is: $COVERAGE"
    echo "TEST_TARGET in unit_test.sh is: $TEST_TARGET"
    echo "CUDA_VISIBLE_DEVICES in unit_test.sh is: $CUDA_VISIBLE_DEVICES"
}

verify_quark(){
    echo "import torch;print(torch.cuda.is_available())"
    python -c 'import torch;print(torch.cuda.is_available())'
    echo "import quark"
    python -c 'import quark'
}

clear_compile_path(){
    COMPILE_DIR="${WKSPACE_ROOT_DIR}/.cache/torch_extensions/py39_cpu/kernel_ext"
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
        echo "QUARK_NIGHTLY=TRUE python setup.py sdist bdist_wheel -d output_whl"
        QUARK_NIGHTLY=TRUE python setup.py sdist bdist_wheel -d output_whl
        pip install output_whl/*.whl
    fi
}

unit_test(){
    export HF_HOME="./"
    cd ${WKSPACE_ROOT_DIR}/test
    conda activate quark_reg_ort17
    ./install_requirements.sh
    if [ "$COVERAGE" == "TRUE" ]; then
        echo "Running unit test with COVERAGE=$COVERAGE in multi ort envs..."
        if [[ "$TEST_TARGET" == "torch" || "$TEST_TARGET" == "all" ]]; then
            # Make sure the CI actually runs tests on GPU.
            python -c "import torch; assert torch.cuda.is_available();"
            pytest -s --cov-config=setup.cfg --cov=../quark/torch --cov=../quark/shares --cov=../quark/__init__.py --cov-append test_for_torch/

            # Run accelerate tests separately, as `accelerate` is not a dependency of Quark.
            pip install accelerate
            pytest -s --cov-config=setup.cfg --cov=../quark/torch --cov=../quark/shares --cov=../quark/__init__.py --cov-append test_for_torch/ -m "accelerate_test"

            mv .coverage .coverage_torch
        fi
        if [[ "$TEST_TARGET" == "onnx" || "$TEST_TARGET" == "all" ]]; then
            pytest -s --cov-config=setup.cfg --cov=../quark/onnx --cov=../quark/shares --cov=../quark/__init__.py --cov-append test_for_onnx/
            conda activate quark_reg_ort18
            pytest -s --cov-config=setup.cfg --cov=../quark/onnx --cov=../quark/shares --cov=../quark/__init__.py --cov-append test_for_onnx/
            conda activate quark_reg_ort19
            pytest -s --cov-config=setup.cfg --cov=../quark/onnx --cov=../quark/shares --cov=../quark/__init__.py --cov-append test_for_onnx/
            mv .coverage .coverage_onnx
        fi
    else
        echo "Running unit test without coverage test in multi ort envs..."
        if [[ "$TEST_TARGET" == "torch" ]]; then
            pytest -s test_for_torch/
        elif [[ "$TEST_TARGET" == "onnx" ]]; then
            pytest -s test_for_onnx/
            conda activate quark_reg_ort18
            pytest -s test_for_onnx/
            conda activate quark_reg_ort19
            pytest -s test_for_onnx/
        elif [[ "$TEST_TARGET" == "all" ]]; then
            pytest -s
        fi
    fi
}

combine_cov_rage(){
    # get '.coverage_onnx' or '.coverage_torch' file from gh-pages branch, then combine coverage
    cd ${WKSPACE_ROOT_DIR}/test
    target_subdir=$([ "$BRANCH" == "main" ] && echo "coverage" || echo "$BRANCH/coverage")
    if [[ "$TEST_TARGET" == "torch" ]]; then
        [ -f "${WKSPACE_ROOT_DIR}/gh-pages_branch/${target_subdir}/.coverage_onnx" ] && cp ${WKSPACE_ROOT_DIR}/gh-pages_branch/${target_subdir}/.coverage_onnx ./
    elif [[ "$TEST_TARGET" == "onnx" ]]; then
        [ -f "${WKSPACE_ROOT_DIR}/gh-pages_branch/${target_subdir}/.coverage_torch" ] && cp ${WKSPACE_ROOT_DIR}/gh-pages_branch/${target_subdir}/.coverage_torch ./
    fi
    if [[ -f .coverage_torch && -f .coverage_onnx ]]; then
        echo "start to combine coverage report with .coverage_torch and .coverage_onnx"
        coverage combine --rcfile=setup.cfg --keep .coverage_torch .coverage_onnx
    else
        echo "do not have .coverage_torch or .coverage_onnx, trying to generate .coverage with all the current .coverage files"
        coverage combine --rcfile=setup.cfg --keep .coverage*
    fi
    coverage html --rcfile=setup.cfg -d htmlcov
    # update .coverage_torch and .coverage_onnx to gh-pages for next use
    cp .coverage_* ./htmlcov/
    [ -f "./htmlcov/.gitignore" ] && rm ./htmlcov/.gitignore
    # caculate coverage rate of quark/torch and quark/onnx
    if [[ "$TEST_TARGET" == "torch" || "$TEST_TARGET" == "all" ]]; then
        coverage html --include="../quark/torch/*" -d coverage_torch
    fi
    if [[ "$TEST_TARGET" == "onnx" || "$TEST_TARGET" == "all" ]]; then
        coverage html --include="../quark/onnx/*" -d coverage_onnx
    fi
    coverage xml
}

if [[ -z "${PYTHON_VERSION}" ]]; then
  echo "ERROR: The environment variable PYTHON_VERSION must be set in order to run unit_test.sh, but is not set."
  exit 1
else
  python_version=${PYTHON_VERSION}
fi

# In the CI under the docker image based on ubuntu 20.04, we need to link
# gcov to build `onnxoptimizer` package that does not release a pre-built wheel
# for python 3.12 (otherwise getting `undefined reference to `__gcov_init'`).
# On a local env under ubuntu 24.04 there is no issue, so it is really env-specific here.
if [[ "$python_version" == "3.12" ]]; then
    export LDFLAGS="-fprofile-arcs"
fi

verify_envs
set_conda ${python_version}
verify_quark
clear_compile_path
unit_test
combine_cov_rage
