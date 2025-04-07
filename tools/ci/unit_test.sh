#!/bin/bash
set -e
set -x

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -z "${PYTHON_VERSION}" ]]; then
    echo "ERROR: The environment variable PYTHON_VERSION must be set in order to run unit_test.sh, but is not set."
    exit 1
else
    python_version=${PYTHON_VERSION}
fi

# Common functions needed by the unit test script
source ${HERE}/install_quark.sh

verify_envs() {
    [ -n "$WORKSPACE_ROOT_DIR" ] || WORKSPACE_ROOT_DIR="${HERE}/../../"
    [ -n "$BRANCH" ] || BRANCH="main"
    [ -n "$TEST_TARGET" ] || TEST_TARGET="all"
    echo "WORKSPACE_ROOT_DIR in unit_test.sh is: $WORKSPACE_ROOT_DIR"
    echo "COVERAGE in unit_test.sh is: $COVERAGE"
    echo "TEST_TARGET in unit_test.sh is: $TEST_TARGET"
    echo "CUDA_VISIBLE_DEVICES in unit_test.sh is: $CUDA_VISIBLE_DEVICES"
}

unit_test() {
    export HF_HOME="./"
    cd ${WORKSPACE_ROOT_DIR}/test
    conda activate quark_reg_ort1170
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

            pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/rocm6.2
            pip install transformers==4.49.0
            pip install importlib-metadata
            export CUDA_VISIBLE_DEVICES=6,7
            pytest -s --cov-config=setup.cfg --cov=../quark/torch --cov=../quark/shares --cov-append test_for_torch/ -m "tp_test"

            mv .coverage .coverage_torch
        fi
        if [[ "$TEST_TARGET" == "onnx" || "$TEST_TARGET" == "all" ]]; then
            pytest -s --cov-config=setup.cfg --cov=../quark/onnx --cov=../quark/shares --cov=../quark/__init__.py --cov-append test_for_onnx/
            conda activate quark_reg_ort1180
            pytest -s --cov-config=setup.cfg --cov=../quark/onnx --cov=../quark/shares --cov=../quark/__init__.py --cov-append test_for_onnx/
            conda activate quark_reg_ort1190
            pytest -s --cov-config=setup.cfg --cov=../quark/onnx --cov=../quark/shares --cov=../quark/__init__.py --cov-append test_for_onnx/
            mv .coverage .coverage_onnx
        fi
    else
        echo "Running unit test without coverage test in multi ort envs..."
        if [[ "$TEST_TARGET" == "torch" ]]; then
            pytest -s test_for_torch/
        elif [[ "$TEST_TARGET" == "onnx" ]]; then
            pytest -s test_for_onnx/
            conda activate quark_reg_ort1180
            pytest -s test_for_onnx/
            conda activate quark_reg_ort1190
            pytest -s test_for_onnx/
        elif [[ "$TEST_TARGET" == "all" ]]; then
            pytest -s
        fi
    fi
}

combine_cov_rage() {
    # get '.coverage_onnx' or '.coverage_torch' file from gh-pages branch, then combine coverage
    cd ${WORKSPACE_ROOT_DIR}/test
    target_subdir=$([ "$BRANCH" == "main" ] && echo "coverage" || echo "$BRANCH/coverage")
    if [[ "$TEST_TARGET" == "torch" ]]; then
        [ -f "${WORKSPACE_ROOT_DIR}/gh-pages_branch/${target_subdir}/.coverage_onnx" ] && cp ${WORKSPACE_ROOT_DIR}/gh-pages_branch/${target_subdir}/.coverage_onnx ./
    elif [[ "$TEST_TARGET" == "onnx" ]]; then
        [ -f "${WORKSPACE_ROOT_DIR}/gh-pages_branch/${target_subdir}/.coverage_torch" ] && cp ${WORKSPACE_ROOT_DIR}/gh-pages_branch/${target_subdir}/.coverage_torch ./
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

# In the CI under the docker image based on ubuntu 20.04, we need to link
# gcov to build `onnxoptimizer` package that does not release a pre-built wheel
# for python 3.12 (otherwise getting `undefined reference to `__gcov_init'`).
# On a local env under ubuntu 24.04 there is no issue, so it is really env-specific here.
if [[ "$python_version" == "3.12" ]]; then
    export LDFLAGS="-fprofile-arcs"
fi

verify_envs

# Set-up env for quark with ORT 1.17.0
set_conda ${python_version} quark_reg_ort1170
install_requirements 1.17.0
if [ "$COVERAGE"=="TRUE" ]; then
    install_quark_from_current_src "true"
else
    install_quark_from_current_src "false"
fi
verify_quark_basic_import

if [[ "$TEST_TARGET" == "onnx" || "$TEST_TARGET" == "all" ]]; then
    # Set-up env for quark with ORT 1.18.0
    set_conda ${python_version} quark_reg_ort1180
    install_requirements 1.18.0
    if [ "$COVERAGE"=="TRUE" ]; then
        install_quark_from_current_src "true"
    else
        install_quark_from_current_src "false"
    fi
    verify_quark_basic_import

    # Set-up env for quark with ORT 1.19.0
    set_conda ${python_version} quark_reg_ort1190
    install_requirements 1.19.0
    if [ "$COVERAGE"=="TRUE" ]; then
        install_quark_from_current_src "true"
    else
        install_quark_from_current_src "false"
    fi
    verify_quark_basic_import
fi

clean_quark_torch_extensions_cache
unit_test
combine_cov_rage
