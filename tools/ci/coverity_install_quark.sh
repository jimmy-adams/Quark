#!/bin/bash
set -e

if [[ -z "${PYTHON_VERSION}" ]]; then
  echo "ERROR: The environment variable PYTHON_VERSION must be set, but is not."
  exit 1
fi

if [[ -z "${GITHUB_WORKSPACE}" ]]; then
  echo "ERROR: The environment variable GITHUB_WORKSPACE must be set, but is not."
  exit 1
fi

if [[ -z "${GITHUB_RUN_NUMBER}" ]]; then
  echo "ERROR: The environment variable GITHUB_WORKSPACE must be set, but is not."
  exit 1
fi

set_conda(){
    python_version=$1
    export HOME=${GITHUB_WORKSPACE}
    conda create -y -n quark_reg_ort192 python=${python_version}
    conda init
    source ~/.bashrc
    conda activate quark_reg_ort192
    install_requirements
    pip install onnxruntime==1.19.2
}

install_requirements(){
    pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/rocm6.2
    pip install -r ${GITHUB_WORKSPACE}/requirements.txt
    pip install -r ${GITHUB_WORKSPACE}/test/requirements.txt
    pip install setuptools wheel
    install_quark_from_current_src
}

verify_quark(){
    echo "import torch;print(torch.cuda.is_available())"
    python -c 'import torch;print(torch.cuda.is_available())'
    echo "import quark"
    python -c 'import quark'
}

clear_compile_path(){
    COMPILE_DIR="${GITHUB_WORKSPACE}/.cache/torch_extensions/"
    if [ -d "$COMPILE_DIR" ]; then
        echo "clean the compile dir: ${COMPILE_DIR}"
        rm -rf ${COMPILE_DIR}/
    fi
}

install_quark_from_current_src(){
  cd ${GITHUB_WORKSPACE}
  echo "pip install -e ."
  pip install -e .
}

run_quark_for_coverity(){
    set_conda ${PYTHON_VERSION}
    COVERITY_UNSUPPORTED=1 verify_quark
    clear_compile_path
}

run_quark_for_coverity
