#!/bin/bash

#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

set -e
THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${THIS_DIR}/utils.sh"
configure_ci_verbose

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

accelerator_version=${3,,}
if [[ -z "${accelerator_version}" ]]; then
    echo "ERROR: The input accelerator_version must be set, but is not set."
    exit 1
fi

set_conda() {
    python_version=${1}       # e.g., 3.13 (not 3 nor 313)
    conda_env_name=${2}       # e.g., quark_reg_py313_onnxruntime1222_torch290_transformers457 for python 3.13, onnxruntime 1.22.2, torch 2.9.0 and transformers 4.57
    workspace_root_dir=${3}   # e.g., /root/github/quark
    onnxruntime_version=${4}  # e.g., 1.22.2
    torch_version=${5}        # e.g., 2.9.0
    accelerator_version=${6}        # e.g., cpu, cuda-11.8, cuda-12.1, cuda-12.4, rocm-6.1, rocm-6.2
    transformers_version=${7} # e.g., 4.57
    conda_env_command=${8}    # e.g., one of "activate", "create" or "clone"
                              #       "activate", means only activate the existed conda env named ${conda_env_name}
                              #       "create",   means create a new conda env named ${conda_env_name}
                              #       "clone",    means clone a new conda env named ${conda_env_name} from the existed one ${conda_env_clone_from_env}
    conda_env_clone_from_env=${9}

    export HOME=${workspace_root_dir}
    conda init
    source ~/.bashrc
    if [[ "${conda_env_command}" == "activate" ]]; then
        echo "Skip creating conda env, only activate ${conda_env_name}"
        conda activate ${conda_env_name} || {
            echo "ERROR: conda env ${conda_env_name} does not exist."
            exit 1
        }
    elif [[ "${conda_env_command}" == "create" ]]; then
        echo "Creating & activating conda env ${conda_env_name} ..."
        # pip is appended explicitly because the conda-forge `python` package no longer pulls
        # it in by default; without it, `pip` falls back to base /opt/conda/bin/pip and silently
        # writes to the wrong site-packages while `python` runs from the activated env.
        conda create -y --override-channels -c conda-forge -n ${conda_env_name} python=${python_version} pip
        conda activate ${conda_env_name} || {
            echo "ERROR: conda env ${conda_env_name} does not exist."
            exit 1
        }
    elif [[ "${conda_env_command}" == "clone" ]]; then
	echo "Cloning conda env ${conda_env_name} from ${conda_env_clone_from_env}..."
	conda create --name ${conda_env_name} --clone ${conda_env_clone_from_env}
	conda activate ${conda_env_name} || {
            echo "ERROR: conda env ${conda_env_name} does not exist."
            exit 1
        }
    else
        echo "ERROR: Unsupported conda_env_command: '${conda_env_command}'"
        echo "Supported values: activate, create, clone"
        exit 1
    fi

    # Ensure pip is installed inside the activated env. The conda-forge `python`
    # package no longer pulls pip in by default, so without this `pip` falls
    # back to base /opt/conda/bin/pip and silently writes to the wrong
    # site-packages while `python` runs from the activated env. The `create`
    # branch above already adds pip explicitly, but this safety net also covers
    # the `activate` and `clone` paths used by the prebuilt CI docker images.
    if [[ -n "${CONDA_PREFIX}" && ! -x "${CONDA_PREFIX}/bin/pip" ]]; then
        echo "[set_conda] pip missing from ${CONDA_PREFIX}; installing it into the env."
        conda install -y pip
    fi

    # Install pytorch and onnxruntime before other quark dependencies to make sure the correct variant is selected
    source ${THIS_DIR}/install_torch.sh
    install_torch ${torch_version} ${accelerator_version} ${conda_env_name} ${workspace_root_dir}

    source ${THIS_DIR}/install_onnxruntime.sh
    install_onnxruntime ${onnxruntime_version} ${accelerator_version} ${python_version} ${conda_env_name} ${workspace_root_dir}


    # Install specific transformers version from CI matrix
    # Note: transformers is NOT listed in requirements.txt or test/requirements.txt
    # The version is determined by the CI workflow matrix in:
    # - .github/workflows/ci_unittest_main_torch.yml
    # - .github/workflows/ci_unittest_main_onnx.yml
    # Policy: Test with 2 versions - chosen stable version (4.55.4) and latest version (4.57.0) for future compatibility
    echo "Installing transformers==${transformers_version}..."
    pip install transformers==${transformers_version}

    pip install build setuptools wheel
}

verify_quark_basic_import() {
    python -c 'import torch;print(torch.cuda.is_available())'
    python -c 'import quark; print(quark.__version__)'
}

verify_quark_import_with_kernel_build() {
    # Bare import passes even when the stable-ABI JIT silently failed
    # (loader swallows the exception and leaves kernel_ext=None) -- assert
    # the kernel actually loaded so wheel-packaging regressions fail here.
    python -c "
import quark.torch.kernel
import quark.onnx.operators.custom_ops
from quark.torch.kernel.hw_emulation import extensions
assert extensions.kernel_ext is not None, 'hw_emulation kernel_ext is None -- kernel extension failed to load'
"
}

clean_quark_torch_extensions_cache() {
    root_dir=${1:-${workspace_root_dir}}

    kernel_ext_dir="${root_dir}/.cache/torch_extensions"
    echo "Cleaning the Quark's torch_extensions directory at ${kernel_ext_dir}"
    rm -rfv ${kernel_ext_dir}/
}

install_quark_from_current_src() {
    # Builds Quark against the active conda env's torch (installed by
    # install_torch.sh). --no-build-isolation skips pip's isolated build-env
    # torch download and reuses the conda env's torch directly -- faster and
    # guarantees we test the same torch install_torch.sh installed.

    editable_build=${1,,} # e.g., true or false
    root_dir=${2:-${workspace_root_dir}}

    # Fail fast if the caller forgot to run install_torch first.
    python -c "import torch" 2>/dev/null \
        || { echo "ERROR: torch is not importable; install_torch must run first" >&2; exit 1; }

    # protobuf-protoc-bin / mypy-protobuf are PEP 517 build-system requires
    # (see pyproject.toml); --no-(build-)isolation skips pip's auto-install of
    # those, so they must already be in the active env. Installed here (not in
    # set_conda) to avoid pulling types-protobuf into the lint env, where it
    # would shadow mypy's protobuf stubs and surface latent quark.onnx errors.
    pip install "protobuf-protoc-bin==31.1" mypy-protobuf

    cd ${root_dir}
    if [[ -n "${editable_build}" && ("${editable_build}" == "1" || "${editable_build}" == "true" || "${editable_build}" == "yes") ]]; then
        echo "Installing quark in editable mode"
        pip install --no-build-isolation -e .
    else
        echo "Installing quark from locally built wheel"
        python -m build --no-isolation . --sdist --wheel --outdir output_whl
        pip install output_whl/*.whl
    fi
    export QUARK_SITE_PACKAGES_DIRECTORY=`python -c "import site; print(site.getsitepackages()[0])"`
}

install_quark_from_artifactory() {
    package_name=${1}                   # e.g., amd-quark or amd-quark-nightly
                                        #       amd-quark-nightly uses standard pip install mechanism
                                        #       amd-quark downloads wheel using wget and install it using pip install with local wheel file
    branch_name_or_version=${2:-""}     # e.g., main, release/0.9, 0.10.0.dev20250705

    echo "Installing ${package_name} (${branch_name_or_version}) from artifactory..."

    repo_name="uai-pip-local"
    artifactory_host="xcoartifactory.xilinx.com"
    base_url="https://${artifactory_host}/artifactory"

    if [[ "${package_name}" == "amd-quark-nightly" ]]; then
        package_version=""
        version_regex='^([0-9]+)(\.[0-9]+)+(\.dev[0-9]{8})$'
        if [[ -n ${branch_name_or_version} && "${branch_name_or_version}" =~ ${version_regex} ]]; then
            package_version="==${branch_name_or_version}"
        elif [[ -n ${branch_name_or_version} ]]; then
            echo "ERROR: amd-quark-nightly version should either be with X.Y.Z.devYYYYMMDD or empty!"
            exit 1
        fi
        echo pip install ${package_name}${package_version} --pre --no-cache --trusted-host ${artifactory_host} -i "${base_url}/api/pypi/${repo_name}/simple/"
        pip install ${package_name}${package_version} --pre --no-cache --trusted-host ${artifactory_host} -i "${base_url}/api/pypi/${repo_name}/simple/"
    elif [[ "${package_name}" == "amd-quark" ]]; then
        if [[ "${branch_name_or_version}" =~ ^"release" ]]; then
            part_url="/${branch_name_or_version}"
            search_url="/api/storage"
            base_part_url="/${repo_name}/com/amd/quark"

            part_url="/${branch_name_or_version}"
            if [[ ! "${branch_name_or_version}" =~ ^"release" ]]; then
                echo "${package_name} only supports release branch (e.g., releaseX.Y.Z) or official release versions (e.g., 0.8.2)!"
                # exit 1
            fi

            whlname=$(curl -s "${base_url}${search_url}${base_part_url}${part_url}?lastModified" --insecure https://${artifactory_host} | grep -o 'amd_quark-.*\.\(zip\|whl\|tar.gz\)"' | sed 's/"$//')
            whl_with_url="${base_url}${base_part_url}${part_url}/${whlname}"
            wget --no-check-certificate ${whl_with_url}
            if [[ "${whlname}" == *".whl" ]]; then
                pip install --trusted-host ${artifactory_host} ${whlname}
            fi
            if [[ "${whlname}" == *".zip" ]]; then
                unzip ${whlname}
                zip_name=$(echo "${whlname}" | sed 's/\.zip$//')
                pip install --trusted-host ${artifactory_host} ${zip_name}/*.whl
            fi
            if [[ "${whlname}" == *".tar.gz" ]]; then
                tar -zxvf ${whlname}
                tar_name=$(echo "${whlname}" | sed 's/\.tar\.gz$//')
                pip install --trusted-host ${artifactory_host} ${tar_name}/*.whl
            fi
        else
            echo "${package_name} only supports release branch!"
            exit 1
        fi
    else
        echo "Invalid package_name (${package_name})."
        exit 1
    fi

    # QUARK_SITE_PACKAGES_DIRECTORY is used by CI scripts to find kernels compiled during quark import
    export QUARK_SITE_PACKAGES_DIRECTORY=`python -c "import site; print(site.getsitepackages()[0])"`
}

install_quark_from_wheel_file() {
    wheel_filename=${1}  # e.g., /path/to/amd_quark-0.8.2-py3-none-any.whl

    echo "Installing Quark from local wheel file ${wheel_filename}..."
    artifactory_host="xcoartifactory.xilinx.com"

    if [[ -e "${wheel_filename}" && "${wheel_filename}" == *".whl" ]]; then
        pip install --no-cache --trusted-host ${artifactory_host} ${wheel_filename}
    fi

    # QUARK_SITE_PACKAGES_DIRECTORY is used by CI scripts to find kernels compiled during quark import
    export QUARK_SITE_PACKAGES_DIRECTORY=`python -c "import site; print(site.getsitepackages()[0])"`
}

detect_pytorch_extension_subdir() {
    # Function to detect extension_subdir based on Python version and PyTorch GPU support
    # Returns extension_subdir in the format: py<major><minor>_cu<cuda_major><cuda_minor> or py<major><minor>_cpu
    # Uses the detect_pytorch_extension_dir.py utility from quark.common.utils

    echo "Detecting Pytorch extension_subdir..." >&2
    echo "Python version: $(python --version)" >&2
    echo "CUDA version: $(python -c "import torch; print(torch.version.cuda)")" >&2
    echo "HIP version: $(python -c "import torch; print(torch.version.hip)")" >&2

    # Use the utility from quark.common.utils
    THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    DETECT_SCRIPT="${THIS_DIR}/../../quark/common/utils/detect_pytorch_extension_dir.py"

    if [[ ! -f "${DETECT_SCRIPT}" ]]; then
        echo "ERROR: detect_pytorch_extension_dir.py not found at ${DETECT_SCRIPT}" >&2
        exit 1
    fi

    # Call the Python script and capture output
    extension_subdir=$(python "${DETECT_SCRIPT}" 2>&1)
    if [[ $? -ne 0 ]]; then
        echo "ERROR: Python script failed to execute" >&2
        exit 1
    fi

    echo "Detected Pytorch extension_subdir: ${extension_subdir}" >&2
    echo "${extension_subdir}"
}
