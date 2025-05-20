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

set_conda() {
    python_version=${1}      # e.g., 3.10 (not 3 nor 310)
    conda_env_name=${2}      # e.g., quark_reg_py310_onnxruntime1192_torch251 for python 3.10, onnxruntime 1.19.2 and torch 2.5.1
    workspace_root_dir=${3}  # e.g., /root/github/quark
    onnxruntime_version=${4} # e.g., 1.19.2
    torch_version=${5}       # e.g., 2.5.1 or 2.6

    export HOME=${workspace_root_dir}
    conda create -y --override-channels -c conda-forge -n ${conda_env_name} python=${python_version}
    conda init
    source ~/.bashrc
    conda activate ${conda_env_name}

    # Install pytorch and onnxruntime before other quark dependencies to make sure the correct variant is selected
    if [[ ${torch_version} == "2.5.1" ]]; then
        pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/rocm6.2
    elif [[ ${torch_version} == "2.6.0" ]]; then
        pip install torch~=2.6.0 torchvision --index-url https://download.pytorch.org/whl/rocm6.2.4
    else
        echo "Invalid pytorch version ${torch_version}"
        exit 1
    fi
    pip install onnxruntime==${onnxruntime_version}

    pip install -r ${workspace_root_dir}/requirements.txt
    pip install -r ${workspace_root_dir}/test/requirements.txt
    pip install setuptools wheel
}

verify_quark_basic_import() {
    python -c 'import torch;print(torch.cuda.is_available())'
    python -c 'import quark; print(quark.__version__)'
}

verify_quark_import_with_kernel_build() {
    python -c "import quark.torch.kernel; import quark.onnx.operators.custom_ops"
}

clean_quark_torch_extensions_cache() {
    root_dir=${1:-${workspace_root_dir}}

    kernel_ext_dir="${root_dir}/.cache/torch_extensions"
    echo "Cleaning the Quark's torch_extensions directory at ${kernel_ext_dir}"
    rm -rf ${kernel_ext_dir}/
    custom_ops_dir="${root_dir}/quark/onnx/operators/custom_ops/lib/custom_ops*.so"
    echo "Cleaning the Quark's custom ops at `dirname ${custom_ops_dir}`"
    rm -f ${kernel_ext_dir}
}

install_quark_from_current_src() {
    # Installs quark on the already activated conda environment, if any
    editable_build=${1,,} # e.g., true or false
    root_dir=${2:-${workspace_root_dir}}

    cd ${root_dir}
    if [[ -n "${editable_build}" && ("${editable_build}" == "1" || "${editable_build}" == "true" || "${editable_build}" == "yes") ]]; then
        echo "Installing quark in editable mode"
        pip install -e .
    else
        echo "Installing quark from locally built wheel"
        QUARK_NIGHTLY=TRUE python setup.py sdist bdist_wheel -d output_whl
        pip install output_whl/*.whl
    fi
    export QUARK_SITE_PACKAGES_DIRECTORY=`python -c "import site; print(site.getsitepackages()[0])"`
}

install_quark_from_artifactory() {
    branch_name=${1}  # e.g., main

    base_url="https://xcoartifactory.xilinx.com/artifactory"
    search_url="/api/storage"
    base_part_url="/uai-pip-local/com/amd/quark"
    if echo "$branch_name" | grep -q "release"; then
        part_url="/${branch_name}"
    else
        part_url="/main/nightly"
    fi
    whlname=$(curl -s "${base_url}${search_url}${base_part_url}${part_url}?lastModified" --insecure https://xcoartifactory.xilinx.com | grep -o 'amd_quark-.*\.\(zip\|whl\|tar.gz\)"' | sed 's/"$//')
    whl_with_url="${base_url}${base_part_url}${part_url}/${whlname}"
    wget --no-check-certificate ${whl_with_url}
    if [[ "${whlname}" == *".whl" ]]; then
        pip install --trusted-host xcoartifactory.xilinx.com ${whlname}
    fi
    if [[ "${whlname}" == *".zip" ]]; then
        unzip ${whlname}
        zip_name=$(echo "${whlname}" | sed 's/\.zip$//')
        pip install --trusted-host xcoartifactory.xilinx.com ${zip_name}/*.whl
    fi
    if [[ "${whlname}" == *".tar.gz" ]]; then
        tar -zxvf ${whlname}
        tar_name=$(echo "${whlname}" | sed 's/\.tar\.gz$//')
        pip install --trusted-host xcoartifactory.xilinx.com ${tar_name}/*.whl
    fi
    # QUARK_SITE_PACKAGES_DIRECTORY is used by CI scripts to find kernels compiled during quark import
    export QUARK_SITE_PACKAGES_DIRECTORY=`python -c "import site; print(site.getsitepackages()[0])"`
}
