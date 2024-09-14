#!/bin/bash

set_conda(){
    python_version=$1
    export HOME=/scratch
    conda create -y -n quark_reg_ort17 python=${python_version}
    conda create -y -n quark_reg_ort18 python=${python_version}
    conda init
    source ~/.bashrc
    conda activate quark_reg_ort17
    install_requirements
    pip install onnxruntime==1.17.0
    conda activate quark_reg_ort18
    install_requirements
    pip install onnxruntime==1.18.0
}

install_requirements(){
    pip install torch==2.3.0+rocm6.0 -f https://download.pytorch.org/whl/torch_stable.html
    pip install torchvision==0.18.0+rocm6.0 -f https://download.pytorch.org/whl/torch_stable.html
    pip install -r ${WKSPACE_ROOT_DIR}/requirements.txt
    pip install -r ${WKSPACE_ROOT_DIR}/test/requirements.txt
    pip install setuptools wheel
    install_quark_from_current_src
}
verify_envs(){
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    [ -n "$WKSPACE_ROOT_DIR" ] || WKSPACE_ROOT_DIR="${SCRIPT_DIR}/../../"
    [ -n "$BRANCH" ] || BRANCH="main"
    echo "WKSPACE_ROOT_DIR in unit_test.sh is: $WKSPACE_ROOT_DIR"
    echo "COVERAGE in test.sh is: $COVERAGE"
}

verify_quark(){
    echo "import torch;print(torch.cuda.is_available())"
    python -c 'import torch;print(torch.cuda.is_available())'
    echo "import quark"
    python -c 'import quark'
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
        echo "NIGHTLY=TRUE python setup.py sdist bdist_wheel -d output_whl"
        NIGHTLY=TRUE python setup.py sdist bdist_wheel -d output_whl
        pip install output_whl/*.whl
    fi
}

unit_test(){
    set -e
    trap clear_wkspace ERR
    export HF_HOME="./"
    cd ${WKSPACE_ROOT_DIR}
    ./test/install_requirements.sh
    if [ "$COVERAGE"=="TRUE" ]; then
        cd ${WKSPACE_ROOT_DIR}/test
        echo "Running unit test with COVERAGE=$COVERAGE in multi ort envs..."
        conda activate quark_reg_ort17
        pytest -s --cov=../quark/ --cov-append --cov-report=html test_for_torch/
        pytest -s --cov=../quark/ --cov-append --cov-report=html test_for_onnx/
        conda activate quark_reg_ort18
        pytest -s --cov=../quark/ --cov-append --cov-report=html test_for_onnx/
        set +e
        get_torch_and_onnx_coverage
        [ -f "./htmlcov/.gitignore" ] && rm ./htmlcov/.gitignore
    else
        echo "Running ./test/run_all_test.sh..."
        ./test/run_all_test.sh
        set +e
    fi
}

get_torch_and_onnx_coverage(){
    echo "start to get coverage of quark/torch and quark/onnx"
    cd ${WKSPACE_ROOT_DIR}/test
    pip install coverage
    coverage html --include="../quark/torch/*" -d coverage_torch
    coverage html --include="../quark/onnx/*" -d coverage_onnx
    if [[ -f htmlcov/index.html && -f htmlcov/class_index.html && -f htmlcov/function_index.html && -f coverage_torch/index.html && -f coverage_onnx/index.html ]]; then
        coverage_torch=$(grep -oP '<span class="pc_cov">\K[0-9]+%' coverage_torch/index.html)
        coverage_onnx=$(grep -oP '<span class="pc_cov">\K[0-9]+%' coverage_onnx/index.html)
        sed -i "s|<h1>Coverage report|<h1>Coverage of quark|g" htmlcov/index.html
        sed -i "/<\/h1>/a <br>\n<h2>Coverage of quark/torch:\n\t<span class=\"pc_cov\">$coverage_torch</span>\n</h2> \n<h2>Coverage of quark/onnx:\n\t<span class=\"pc_cov\">$coverage_onnx</span>\n</h2>" htmlcov/index.html
        sed -i "s|<h1>Coverage report|<h1>Coverage of quark|g" htmlcov/class_index.html
        sed -i "/<\/h1>/a <br>\n<h2>Coverage of quark/torch:\n\t<span class=\"pc_cov\">$coverage_torch</span>\n</h2> \n<h2>Coverage of quark/onnx:\n\t<span class=\"pc_cov\">$coverage_onnx</span>\n</h2>" htmlcov/class_index.html
        sed -i "s|<h1>Coverage report|<h1>Coverage of quark|g" htmlcov/function_index.html
        sed -i "/<\/h1>/a <br>\n<h2>Coverage of quark/torch:\n\t<span class=\"pc_cov\">$coverage_torch</span>\n</h2> \n<h2>Coverage of quark/onnx:\n\t<span class=\"pc_cov\">$coverage_onnx</span>\n</h2>" htmlcov/function_index.html
    else
        echo "coverage results(five html files) do not exist."
    fi
}

clear_wkspace(){
    echo "docker starts with root permission, so needs to change the files' permission in workspace."
    if [ "$(id -u)" -eq 0 ]; then
        chmod -R 777 ${WKSPACE_ROOT_DIR}
    fi
}

verify_envs
set_conda 3.9
verify_quark
clear_compile_path
unit_test
clear_wkspace
