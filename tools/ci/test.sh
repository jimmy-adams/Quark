#!/bin/bash
set -e
set -x

# Common functions needed by the unit test script
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source ${HERE}/install_quark.sh

record_env() {
    log_dir=$1
    [ ! -d ${log_dir} ] && mkdir -p ${log_dir}
    hostname=$(hostname)
    gcc_version=$(gcc --version | head -n1)
    # cuda_version=$(nvcc --version | grep "Cuda compilation tools")
    # in nightly whl: 0.8.1+787abaf+787abaf, in release whl: 0.8rc4+eb4094f
    # remove the current path from sys.path, otherwise it will import quark from current path.
    quark_version=$(python -c "
try:
    import sys
    sys.path = [p for p in sys.path if p != '']
    import quark
    print(f'{quark.__version__}+{quark.git_version}')
except Exception as e:
    print('unknown')
")
    torch_version=$(python -c 'import torch; print(torch.__version__)')
    echo -e "hostname: ${hostname} \ngcc_version: ${gcc_version} \nquark_version: ${quark_version} \ntorch_version: ${torch_version}" >${log_dir}/quant_env.md
    conda env export >>${log_dir}/quant_env.md
    pip freeze >>${log_dir}/quant_env.md
}

del_torch_in_requirements() {
    find "$WORKSPACE_ROOT_DIR" -type f -name "requirements.txt" | while read file; do
        if grep -Eq '^(torch|torchvision)$' "$file"; then
            echo "Removing lines containing only 'torch' or 'torchvision' from $file"
            sed -i -e '/^torch$/d' -e '/^torchvision$/d' "$file"
        fi
    done
}

# TODO: Unify this with set_conda at tools/ci/install_quark.sh
#       What do we need? update golden numbers after updating torch, torchvision and transformers?
set_conda_for_regression() {
    python_version=$1
    export HOME=${WORKSPACE_ROOT_DIR}
    conda create -y -n quark_reg python=${python_version}
    conda init
    source ~/.bashrc
    conda activate quark_reg
    pip install torch==2.3.0+rocm6.0 -f https://download.pytorch.org/whl/torch_stable.html
    pip install torchvision==0.18.0+rocm6.0 -f https://download.pytorch.org/whl/torch_stable.html
    pip install -r ${WORKSPACE_ROOT_DIR}/requirements.txt
    pip install -r ${WORKSPACE_ROOT_DIR}/test/requirements.txt
    pip install setuptools wheel
    pip install transformers==4.43.2
}

verify_envs() {
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    [ -n "$WORKSPACE_ROOT_DIR" ] || WORKSPACE_ROOT_DIR="${SCRIPT_DIR}/../../"
    [ -n "$BRANCH" ] || BRANCH="main"
    [ -n "$TRIGGER" ] || TRIGGER="maynotaction"
    echo "HUGGINGFACE_HUB_CACHE in test.sh is: $HUGGINGFACE_HUB_CACHE"
    echo "HF_DATASETS_CACHE in test.sh is: $HF_DATASETS_CACHE"
    echo "CUDA_VISIBLE_DEVICES in test.sh is: $CUDA_VISIBLE_DEVICES"
    echo "WORKSPACE_ROOT_DIR in test.sh is: $WORKSPACE_ROOT_DIR"
    echo "PRETRAINED_MODEL_DIR in test.sh is: $PRETRAINED_MODEL_DIR"
    echo "BRANCH in test.sh is: $BRANCH"
    echo "TRIGGER in test.sh is: $TRIGGER"
    echo "IMAGE_DATA_DIR in test.sh is: $IMAGE_DATA_DIR"
    echo "DEVICE in test.sh is: $DEVICE"
    echo "TEST_FROM_SOURCE in test.sh is: ${TEST_FROM_SOURCE}"
}

run_torch_regression() {
    cd ${WORKSPACE_ROOT_DIR}/examples/torch/language_modeling/llm_ptq/internal_scripts/
    chmod a+x run_regression_testing_export.sh
    HUGGINGFACE_HUB_CACHE=$HUGGINGFACE_HUB_CACHE HF_DATASETS_CACHE=$HF_DATASETS_CACHE CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES PRETRAINED_MODEL_DIR=$PRETRAINED_MODEL_DIR WORKSPACE_ROOT_DIR=$WORKSPACE_ROOT_DIR ./run_regression_testing_export.sh
    cd ${WORKSPACE_ROOT_DIR}/examples/torch/vision/internal_scripts/
    chmod a+x run_regression_test.sh
    IMAGE_DATA_DIR=$IMAGE_DATA_DIR WORKSPACE_ROOT_DIR=$WORKSPACE_ROOT_DIR ./run_regression_test.sh
    cd ${WORKSPACE_ROOT_DIR}/examples/torch/diffusers/
    chmod a+x internal_scripts/run_regression.sh
    HUGGINGFACE_HUB_CACHE=$HUGGINGFACE_HUB_CACHE HF_DATASETS_CACHE=$HF_DATASETS_CACHE CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES WORKSPACE_ROOT_DIR=$WORKSPACE_ROOT_DIR internal_scripts/run_regression.sh
}

run_onnx_regression() {
    cd ${WORKSPACE_ROOT_DIR}/examples/onnx/internal_scripts/
    IMAGE_DATA_DIR=$IMAGE_DATA_DIR WORKSPACE_ROOT_DIR=$WORKSPACE_ROOT_DIR ./run_all_onnx_examples_regression.sh
}

summarize_torch_results() {
    cd ${WORKSPACE_ROOT_DIR}/tools/ci/
    pip install -r requirements.txt
    python analyze_reg_result.py ${WORKSPACE_ROOT_DIR}/logs_regression_test ${WORKSPACE_ROOT_DIR}/logs_regression_test golden/llm_MI210_accs.csv golden/vision_MI210_accs.csv golden/diffusers_MI210.csv
}

summarize_onnx_results() {
    cd ${WORKSPACE_ROOT_DIR}/tools/ci/
    pip install -r requirements.txt
    cp sphinx_reg_result/index_onnx.rst sphinx_reg_result/index.rst
    python analyze_onnx_results.py ${WORKSPACE_ROOT_DIR}/logs_regression_test ${WORKSPACE_ROOT_DIR}/logs_regression_test golden/onnx_llm_MI210_accs.csv golden/onnx_cnn_MI210_accs.csv
}

turn_results_to_htmls() {
    cd ${WORKSPACE_ROOT_DIR}/tools/ci/
    cp -r ${WORKSPACE_ROOT_DIR}/logs_regression_test/* ./sphinx_reg_result/
    sphinx-build -M html sphinx_reg_result ./_docs_build/
}

verify_envs
cd ${WORKSPACE_ROOT_DIR}
del_torch_in_requirements
set_conda_for_regression 3.9
if [[ -n "${TEST_FROM_SOURCE}" && ("${TEST_FROM_SOURCE}" == "1" || "${TEST_FROM_SOURCE,,}" == "true" || "${TEST_FROM_SOURCE,,}" == "yes") ]]; then
    install_quark_from_current_src "false"
else
    install_quark_from_artifactory $BRANCH
fi
verify_quark_basic_import
clean_quark_torch_extensions_cache
record_env ${WORKSPACE_ROOT_DIR}/logs_regression_test

if [ "${DEVICE}" == "gpu" ]; then
    run_torch_regression
    summarize_torch_results
fi

if [ "${DEVICE}" == "cpu" ]; then
    # cpu cases now run on rocm server, so use the same steps to install conda env. after changed to cpu server, needs to use different conda env.
    run_onnx_regression
    summarize_onnx_results
fi
turn_results_to_htmls
