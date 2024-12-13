#!/bin/bash

record_env() {
    log_dir=$1
    [ ! -d ${log_dir} ] && mkdir -p ${log_dir}
    hostname=$(hostname)
    gcc_version=$(gcc --version | head -n1)
    # cuda_version=$(nvcc --version | grep "Cuda compilation tools")
    quark_version=$(python -c '
try:
    import quark
    if hasattr(quark, "is_release") and quark.is_release and hasattr(quark, "git_version"):
        print(f"{quark.__version__}+{quark.git_version}")
    else:
        print(quark.__version__)
except Exception as e:
    print("unknown")
')
    torch_version=$(python -c 'import torch; print(torch.__version__)')
    echo -e "hostname: ${hostname} \ngcc_version: ${gcc_version} \nquark_version: ${quark_version} \ntorch_version: ${torch_version}" > ${log_dir}/quant_env.md
    conda env export >> ${log_dir}/quant_env.md
    pip freeze >> ${log_dir}/quant_env.md
}

del_torch_in_requirements(){
    search_dir="../../"
    find "$search_dir" -type f -name "requirements.txt" | while read file; do
        if grep -Eq '^(torch|torchvision)$' "$file"; then
            echo "Removing lines containing only 'torch' or 'torchvision' from $file"
            sed -i -e '/^torch$/d' -e '/^torchvision$/d' "$file"
        fi
    done
}
install_quark_from_artifactory(){
    branch_name=$1
    base_url="https://xcoartifactory/artifactory"
    search_url="/api/storage"
    base_part_url="/uai-pip-local/com/amd/quark"
    if echo "$branch_name" | grep -q "release"; then
        part_url="/${branch_name}"
    else
        part_url="/main/nightly"
    fi
    whlname=$(curl -s "${base_url}${search_url}${base_part_url}${part_url}?lastModified" --insecure https://xcoartifactory | grep -o 'quark_amd-.*\.\(zip\|whl\|tar.gz\)"' | sed 's/"$//')
    whl_with_url="${base_url}${base_part_url}${part_url}/${whlname}"
    wget --no-check-certificate $whl_with_url
    if [[ "$whlname" == *".whl" ]]; then
        pip install --trusted-host xcoartifactory $whlname
    fi
    if [[ "$whlname" == *".zip" ]]; then
        unzip $whlname
        zip_name=$(echo "$whlname" | sed 's/\.zip$//')
        pip install --trusted-host xcoartifactory ${zip_name}/*.whl
    fi
    if [[ "$whlname" == *".tar.gz" ]]; then
        tar -zxvf $whlname
        tar_name=$(echo "$whlname" | sed 's/\.tar\.gz$//')
        pip install  --trusted-host xcoartifactory  ${tar_name}/*.whl
    fi
}

install_quark_from_current_src(){
    # QUARK_NIGHTLY=true can get commitid
    if ! git config --local --get-all safe.directory | grep -q "^$WKSPACE_ROOT_DIR$"; then
        git config --local --add safe.directory $WKSPACE_ROOT_DIR
    fi
    cd $WKSPACE_ROOT_DIR
    QUARK_NIGHTLY=TRUE python setup.py sdist bdist_wheel -d output_whl
    pip install output_whl/*.whl
}

set_conda(){
    python_version=$1
    export HOME=${WKSPACE_ROOT_DIR}
    conda create -y -n quark_reg python=${python_version}
    conda init
    source ~/.bashrc
    conda activate quark_reg
    pip install torch==2.3.0+rocm6.0 -f https://download.pytorch.org/whl/torch_stable.html
    pip install torchvision==0.18.0+rocm6.0 -f https://download.pytorch.org/whl/torch_stable.html
    pip install -r ${WKSPACE_ROOT_DIR}/requirements.txt
    pip install -r ${WKSPACE_ROOT_DIR}/test/requirements.txt
    pip install setuptools wheel
    pip install transformers==4.43.2
}

verify_envs(){
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    [ -n "$WKSPACE_ROOT_DIR" ] || WKSPACE_ROOT_DIR="${SCRIPT_DIR}/../../"
    [ -n "$BRANCH" ] || BRANCH="main"
    [ -n "$TRIGGER" ] || TRIGGER="maynotaction"
    echo "HUGGINGFACE_HUB_CACHE in test.sh is: $HUGGINGFACE_HUB_CACHE"
    echo "HF_DATASETS_CACHE in test.sh is: $HF_DATASETS_CACHE"
    echo "CUDA_VISIBLE_DEVICES in test.sh is: $CUDA_VISIBLE_DEVICES"
    echo "WKSPACE_ROOT_DIR in test.sh is: $WKSPACE_ROOT_DIR"
    echo "PRETRAINED_MODEL_DIR in test.sh is: $PRETRAINED_MODEL_DIR"
    echo "BRANCH in test.sh is: $BRANCH"
    echo "TRIGGER in test.sh is: $TRIGGER"
    echo "IMAGE_DATA_DIR in test.sh is: $IMAGE_DATA_DIR"
    echo "DEVICE in test.sh is: $DEVICE"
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

run_torch_regression(){
    cd ${WKSPACE_ROOT_DIR}/examples/torch/language_modeling/llm_ptq/internal_scripts/
    chmod a+x run_regression_testing_export.sh
    HUGGINGFACE_HUB_CACHE=$HUGGINGFACE_HUB_CACHE HF_DATASETS_CACHE=$HF_DATASETS_CACHE CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES PRETRAINED_MODEL_DIR=$PRETRAINED_MODEL_DIR WKSPACE_ROOT_DIR=$WKSPACE_ROOT_DIR ./run_regression_testing_export.sh
    cd ${WKSPACE_ROOT_DIR}/examples/torch/vision/internal_scripts/
    chmod a+x run_regression_test.sh
    IMAGE_DATA_DIR=$IMAGE_DATA_DIR WKSPACE_ROOT_DIR=$WKSPACE_ROOT_DIR ./run_regression_test.sh
    cd ${WKSPACE_ROOT_DIR}/examples/torch/diffusers/
    chmod a+x internal_scripts/run_regression.sh
    HUGGINGFACE_HUB_CACHE=$HUGGINGFACE_HUB_CACHE HF_DATASETS_CACHE=$HF_DATASETS_CACHE CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES WKSPACE_ROOT_DIR=$WKSPACE_ROOT_DIR internal_scripts/run_regression.sh
}

run_onnx_regression(){
    cd ${WKSPACE_ROOT_DIR}/examples/onnx/internal_scripts/
    IMAGE_DATA_DIR=$IMAGE_DATA_DIR WKSPACE_ROOT_DIR=$WKSPACE_ROOT_DIR ./run_all_onnx_examples_regression.sh
}

summarize_torch_results(){
    cd ${WKSPACE_ROOT_DIR}/tools/ci/
    pip install -r  requirements.txt
    python analyze_reg_result.py ${WKSPACE_ROOT_DIR}/logs_regression_test ${WKSPACE_ROOT_DIR}/logs_regression_test golden/llm_MI210_accs.csv golden/vision_MI210_accs.csv golden/diffusers_MI210.csv
}

summarize_onnx_results(){
    cd ${WKSPACE_ROOT_DIR}/tools/ci/
    pip install -r requirements.txt
    cp sphinx_reg_result/index_onnx.rst sphinx_reg_result/index.rst
    python analyze_onnx_results.py ${WKSPACE_ROOT_DIR}/logs_regression_test ${WKSPACE_ROOT_DIR}/logs_regression_test golden/onnx_llm_MI210_accs.csv golden/onnx_cnn_MI210_accs.csv
}

turn_results_to_htmls(){
    cd ${WKSPACE_ROOT_DIR}/tools/ci/
    cp -r ${WKSPACE_ROOT_DIR}/logs_regression_test/* ./sphinx_reg_result/
    sphinx-build -M html sphinx_reg_result ./_docs_build/
}

verify_envs
del_torch_in_requirements
set_conda 3.9
if [ "${TRIGGER}" == "workflow_dispatch" ]; then
    install_quark_from_current_src
else
    install_quark_from_artifactory $BRANCH
fi
verify_quark
clear_compile_path
record_env ${WKSPACE_ROOT_DIR}/logs_regression_test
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

# docker starts with root permission
if [ "$(id -u)" -eq 0 ]; then
    chown -R 95777:10115 ${WKSPACE_ROOT_DIR}/tools/ci/_docs_build/
    chmod -R 777 ${WKSPACE_ROOT_DIR}
fi
