#!/bin/bash
set -e
set -x

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python_version=${1}
if [[ -z "${python_version}" ]]; then
    echo "ERROR: The input python_version must be set, but is not set."
    exit 1
fi

workspace_root_dir=${2}
if [[ -z "${workspace_root_dir}" ]]; then
    echo "ERROR: The input workspace_root_dir must be set, but is not set."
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

hardware_type=${5,,}
if [[ -z "${hardware_type}" ]]; then
    echo "ERROR: The input hardware_type must be set, but is not set."
    exit 1
fi

transformers_version=${6}
if [[ -z "${transformers_version}" ]]; then
    echo "ERROR: The input transformers_version must be set, but is not set."
    exit 1
fi

path_or_url_to_quark_wheel=${7:-""}
if [[ -z "${path_or_url_to_quark_wheel}" ]]; then
    echo "INFO: The input path_or_url_to_quark_wheel was not set. Local quark repo will be used instead."
fi

# Common functions needed by the unit test script
source ${THIS_DIR}/utils.sh

source ${THIS_DIR}/install_quark.sh ${python_version} ${workspace_root_dir} ${hardware_type}
conda_llm_env_name="quark_reg_py${python_version//./}_onnxruntime${onnxruntime_version//./}_torch${torch_version//./}_llm"
conda_vision_env_name="quark_reg_py${python_version//./}_onnxruntime${onnxruntime_version//./}_torch${torch_version//./}_vision"
conda_diffusers_env_name="quark_reg_py${python_version//./}_onnxruntime${onnxruntime_version//./}_torch${torch_version//./}_diffusers"
conda_onnx_env_name="quark_reg_py${python_version//./}_onnxruntime${onnxruntime_version//./}_torch${torch_version//./}_onnx"
conda_results_env_name="quark_summarize_results"
log_dir=${workspace_root_dir}/logs_regression_test

record_env() {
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
    print(f'{quark.__version__}+{quark.version.git_version}')
except Exception as e:
    print('unknown')
")
    if [ -n "${CUDA_VISIBLE_DEVICES}" ]; then
        torch_version=$(python -c 'import torch; print(torch.__version__)')
        echo -e "hostname: ${hostname} \ngcc_version: ${gcc_version} \nquark_version: ${quark_version} \ntorch_version: ${torch_version}" > ${log_dir}/quant_env.md
        echo -e "\n===== LLM ENV: ${conda_llm_env_name} =====" >> ${log_dir}/quant_env.md
        conda env export -n "${conda_llm_env_name}" >> ${log_dir}/quant_env.md 2>/dev/null || echo "Failed to export ${conda_llm_env_name}" >> ${log_dir}/quant_env.md
        conda run -n ${conda_llm_env_name} pip list >> ${log_dir}/quant_env.md

        echo -e "\n===== VISION ENV: ${conda_vision_env_name} =====" >> ${log_dir}/quant_env.md
        conda env export -n "${conda_vision_env_name}" >> ${log_dir}/quant_env.md 2>/dev/null || echo "Failed to export ${conda_vision_env_name}" >> ${log_dir}/quant_env.md
        conda run -n ${conda_vision_env_name} pip list >> ${log_dir}/quant_env.md

        echo -e "\n===== DIFFUSERS ENV: ${conda_diffusers_env_name} =====" >> ${log_dir}/quant_env.md
        conda env export -n "${conda_diffusers_env_name}" >> ${log_dir}/quant_env.md 2>/dev/null || echo "Failed to export ${conda_diffusers_env_name}" >> ${log_dir}/quant_env.md
        conda run -n ${conda_diffusers_env_name} pip list >> ${log_dir}/quant_env.md
    else
        echo -e "hostname: ${hostname} \ngcc_version: ${gcc_version} \nquark_version: ${quark_version}" > ${log_dir}/quant_env.md
        echo -e "\n===== ONNX ENV: ${conda_onnx_env_name} =====" >> ${log_dir}/quant_env.md
        conda env export -n ${conda_onnx_env_name} >> ${log_dir}/quant_env.md
        conda run -n ${conda_onnx_env_name} pip list >> ${log_dir}/quant_env.md
    fi

}

configure_env_vars() {
    # In the CI under the docker image based on ubuntu 20.04, we need to link
    # gcov to build `onnxoptimizer` package that does not release a pre-built wheel
    # for python 3.12 (otherwise getting `undefined reference to `__gcov_init'`).
    # On a local env under ubuntu 24.04 there is no issue, so it is really env-specific here.
    if [[ "${python_version}" == "3.12" ]]; then
        echo "Python 3.12 detected, updating LDFLAGS for gcov"
        export LDFLAGS="-fprofile-arcs"
    fi

    echo "LDFLAGS=${LDFLAGS}"
    echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
    echo "HUGGINGFACE_HUB_CACHE in test.sh is: ${HUGGINGFACE_HUB_CACHE}"
    echo "HF_DATASETS_CACHE in test.sh is: ${HF_DATASETS_CACHE}"
    echo "PRETRAINED_MODEL_DIR in test.sh is: ${PRETRAINED_MODEL_DIR}"
    echo "LOCAL_DATA_CACHE in test.sh is: ${LOCAL_DATA_CACHE}"
}

run_torch_regression() {
    wget https://github.com/mikefarah/yq/releases/latest/download/yq_linux_amd64 -O /usr/local/bin/yq
    chmod +x /usr/local/bin/yq

    set_conda ${python_version} ${conda_llm_env_name} ${workspace_root_dir} ${onnxruntime_version} ${torch_version} ${hardware_type} ${transformers_version} "activate"
    cd ${workspace_root_dir}/examples/torch/language_modeling/llm_ptq/internal_scripts/
    chmod a+x run_regression.sh
    HUGGINGFACE_HUB_CACHE=${HUGGINGFACE_HUB_CACHE} HF_DATASETS_CACHE=${HF_DATASETS_CACHE} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} PRETRAINED_MODEL_DIR=${PRETRAINED_MODEL_DIR} WORKSPACE_ROOT_DIR=${workspace_root_dir} ./run_regression.sh

    set_conda ${python_version} ${conda_vision_env_name} ${workspace_root_dir} ${onnxruntime_version} ${torch_version} ${hardware_type} ${transformers_version} "activate"
    cd ${workspace_root_dir}/examples/torch/vision/internal_scripts/
    chmod a+x run_regression_test.sh
    IMAGE_DATA_DIR="${LOCAL_DATA_CACHE}/Imagenet" WORKSPACE_ROOT_DIR=${workspace_root_dir} ./run_regression_test.sh

    set_conda ${python_version} ${conda_diffusers_env_name} ${workspace_root_dir} ${onnxruntime_version} ${torch_version} ${hardware_type} ${transformers_version} "activate"
    cd ${workspace_root_dir}/examples/torch/diffusers/
    chmod a+x internal_scripts/run_regression.sh
    HUGGINGFACE_HUB_CACHE=${HUGGINGFACE_HUB_CACHE} HF_DATASETS_CACHE=${HF_DATASETS_CACHE} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} WORKSPACE_ROOT_DIR=${workspace_root_dir} internal_scripts/run_regression.sh
}

run_onnx_nightly_regression() {
    set_conda ${python_version} ${conda_onnx_env_name} ${workspace_root_dir} ${onnxruntime_version} ${torch_version} ${hardware_type} ${transformers_version} "activate"
    cd ${workspace_root_dir}/examples/onnx/internal_scripts/
    IMAGE_DATA_DIR="${LOCAL_DATA_CACHE}/Imagenet" WORKSPACE_ROOT_DIR=${workspace_root_dir} ./run_all_onnx_examples_regression.sh
}

run_onnx_weekly_regression() {
    mkdir -p ${log_dir}/onnx_weekly

    find "${workspace_root_dir}/docs/source/tutorials/onnx" -type f -name "*.ipynb" -print0 | while IFS= read -r -d $'\0' notebook_file; do
        dir=$(dirname "${notebook_file}")
        req="${dir}/requirements.txt"

        filename=$(basename "$notebook_file")
        echo "$filename"

        cd "${dir}"
        echo "$(pwd)"

        if [ -f "$req" ]; then
            echo "[QUARK-INFO] Installing requirements for path: ${req}"
            pip install -r "${req}"
        else
            echo "[QUARK-INFO] No local requirements.txt is found under the directory ${dir}. Installation is skipped."
        fi

        echo "Executing: ${notebook_file}"
        jupyter nbconvert --inplace --debug --execute "${notebook_file}" > ${workspace_root_dir}/logs_regression_test/onnx_weekly/${filename}.log 2>&1

        cd "${workspace_root_dir}"
    done
}

summarize_torch_results() {
    cd ${workspace_root_dir}/tools/ci/
    set_conda ${python_version} ${conda_results_env_name} ${workspace_root_dir} ${onnxruntime_version} ${torch_version} ${hardware_type} ${transformers_version} "activate"
    pip install -r requirements.txt
    python analyze_torch_results.py --llm_config_csv ../../logs_regression_test/llm_config.csv --llm_golden_csv golden/llm_MI250_accs.csv --vision_golden_csv golden/vision_MI210_accs.csv --diffusers_golden_csv golden/diffusers_MI210.csv --log_dir ../../logs_regression_test/ --output_dir ../../logs_regression_test/
}

summarize_onnx_nightly_results() {
    cd ${workspace_root_dir}/tools/ci/
    set_conda ${python_version} ${conda_results_env_name} ${workspace_root_dir} ${onnxruntime_version} ${torch_version} ${hardware_type} ${transformers_version} "activate"
    pip install -r requirements.txt
    cp sphinx_reg_result/index_onnx.rst sphinx_reg_result/index.rst
    python analyze_onnx_nightly_results.py ${workspace_root_dir}/logs_regression_test ${workspace_root_dir}/logs_regression_test golden/onnx_cnn_MI210_accs_nightly.csv
}

summarize_onnx_weekly_results() {
    cd ${workspace_root_dir}/tools/ci/
    pip install -r requirements.txt
    cp sphinx_reg_result/index_onnx.rst sphinx_reg_result/index.rst
    python analyze_onnx_weekly_results.py ${workspace_root_dir}/logs_regression_test/onnx_weekly ${workspace_root_dir}/logs_regression_test/onnx_weekly golden/onnx_cnn_MI210_accs_weekly.csv
}

turn_results_to_htmls() {
    cd ${workspace_root_dir}/docs
    bash install_requirements.sh
    pip install recommonmark sphinx-markdown-tables sphinx_pdj_theme
    cd ${workspace_root_dir}/tools/ci/
    cp -r ${workspace_root_dir}/logs_regression_test/* ./sphinx_reg_result/
    sphinx-build -M html sphinx_reg_result ./_docs_build/ --show-traceback
}

configure_env_vars
cd ${workspace_root_dir}
mkdir -p ${log_dir}

if [ -n "${CUDA_VISIBLE_DEVICES}" ]; then
    set_conda ${python_version} ${conda_llm_env_name} ${workspace_root_dir} ${onnxruntime_version} ${torch_version} ${hardware_type} ${transformers_version} "clone" "quark-env"
    if [[ -n "${path_or_url_to_quark_wheel}" ]]; then
        echo "Installing Quark from local wheel without code-coverage analysis..."
        if ! is_path "${path_or_url_to_quark_wheel}"; then
            echo "${path_or_url_to_quark_wheel} is not a valid quark file path or url."
            exit 1
        fi
        install_quark_from_wheel_file ${path_or_url_to_quark_wheel}
    else
        echo "Installing Quark from source without code-coverage analysis..."
        install_quark_from_current_src "false" ${workspace_root_dir}
    fi
    verify_quark_basic_import
    clean_quark_torch_extensions_cache
    # Need to precompile torch cpp ext to enable parallel testing
    # Otherwise, parallel builds torch cpp ext. for each test would fail as they use the same Quark folder
    verify_quark_import_with_kernel_build
    set_conda ${python_version} ${conda_vision_env_name}    ${workspace_root_dir} ${onnxruntime_version} ${torch_version} ${hardware_type} ${transformers_version} "clone" ${conda_llm_env_name}
    set_conda ${python_version} ${conda_diffusers_env_name} ${workspace_root_dir} ${onnxruntime_version} ${torch_version} ${hardware_type} ${transformers_version} "clone" ${conda_llm_env_name}
    set_conda ${python_version} ${conda_results_env_name}   ${workspace_root_dir} ${onnxruntime_version} ${torch_version} ${hardware_type} ${transformers_version} "clone" ${conda_llm_env_name}
    run_torch_regression
    summarize_torch_results
else
    # cpu cases now run on rocm server, so use the same steps to install conda env. after changed to cpu server, needs to use different conda env.
    set_conda ${python_version} ${conda_onnx_env_name} ${workspace_root_dir} ${onnxruntime_version} ${torch_version} ${hardware_type} ${transformers_version} "clone" "quark-env"
    conda install --override-channels -c conda-forge -y 'libstdcxx-ng>=12.2.0'
    if [[ -n "${path_or_url_to_quark_wheel}" ]]; then
        echo "Installing Quark from local wheel without code-coverage analysis..."
        if ! is_path "${path_or_url_to_quark_wheel}"; then
            echo "${path_or_url_to_quark_wheel} is not a valid quark file path or url."
            exit 1
        fi
        install_quark_from_wheel_file ${path_or_url_to_quark_wheel}
    else
        echo "Installing Quark from source without code-coverage analysis..."
        install_quark_from_current_src "false" ${workspace_root_dir}
    fi
    verify_quark_basic_import
    clean_quark_torch_extensions_cache
    # Need to precompile torch cpp ext to enable parallel testing
    # Otherwise, parallel builds torch cpp ext. for each test would fail as they use the same Quark folder
    verify_quark_import_with_kernel_build
    set_conda ${python_version} ${conda_results_env_name} ${workspace_root_dir} ${onnxruntime_version} ${torch_version} ${hardware_type} ${transformers_version} "clone" ${conda_onnx_env_name}
    run_onnx_nightly_regression
    summarize_onnx_nightly_results
fi

record_env
turn_results_to_htmls
