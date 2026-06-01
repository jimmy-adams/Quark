#!/bin/bash

#
# Copyright (C) 2025 - 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

set -e
THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${THIS_DIR}/ci/utils.sh"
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

transformers_version=${5}
if [[ -z "${transformers_version}" ]]; then
    echo "ERROR: The input transformers_version must be set, but is not set."
    exit 1
fi

accelerator_version=${6,,}
if [[ -z "${accelerator_version}" ]]; then
    echo "ERROR: The input accelerator_version must be set, but is not set."
    exit 1
fi

package_dir=${7,,}
if [[ -z "${package_dir}" ]]; then
    echo "ERROR: The input package_dir must be set, but is not set."
    exit 1
fi
mkdir -p ${package_dir}
# Absolute path so the doc build (which cd's around) can reuse this wheel.
package_dir_abs="$(cd "${package_dir}" && pwd)"

skip_doc_build=${8:-"0"}

build_universal=${9:-"0"}

echo "Building Quark wheel package and saving into ${package_dir} (current dir `pwd`)..."
# protobuf-protoc-bin / mypy-protobuf are PEP 517 build-system requires (see
# pyproject.toml); we build with --no-isolation below so they must be present
# in the active env.
pip install build setuptools wheel "protobuf-protoc-bin==31.1" mypy-protobuf

# Torch-less throwaway venv -> bare py3-none-any wheel (no +torch tag, no _C);
# the conda env keeps torch for docs/smoke and protoc tools stay on PATH.
# --skip-dependency-check bypasses the torch>=2.2 build require, unmet here.
build_python="python"
build_extra_args=""
if [[ "${build_universal}" == "universal" || "${build_universal}" == "1" || "${build_universal,,}" == "true" ]]; then
    echo "Universal wheel requested: building a bare py3-none-any wheel in a torch-less venv..."
    universal_venv="$(mktemp -d)/uvenv"
    python -m venv "${universal_venv}"
    build_python="${universal_venv}/bin/python"
    "${build_python}" -m pip install --upgrade pip build setuptools wheel
    build_extra_args="--skip-dependency-check"
fi

if [[ -n "${QUARK_RELEASE}" && ( "${QUARK_RELEASE}" == "1" || "${QUARK_RELEASE,,}" == "true" || "${QUARK_RELEASE,,}" == "yes" ) ]]; then
    echo "Building release wheel..."

    QUARK_RELEASE=${QUARK_RELEASE} "${build_python}" -m build --no-isolation ${build_extra_args} . --sdist --wheel --outdir ${package_dir}
    tar_base_name_regex="^[^-]+-[^-]+" # "name-version"
elif [[ -n "${QUARK_NIGHTLY}" && ( "${QUARK_NIGHTLY}" == "1" || "${QUARK_NIGHTLY,,}" == "true" || "${QUARK_NIGHTLY,,}" == "yes" ) ]]; then
    echo "Building nightly wheel..."
    QUARK_NIGHTLY=${QUARK_NIGHTLY} "${build_python}" -m build --no-isolation ${build_extra_args} . --sdist --wheel --outdir ${package_dir}
    tar_base_name_regex="^[^-]+-[^-]+" # "name-version"
else
    echo "Building regular wheel..."
    "${build_python}" -m build --no-isolation ${build_extra_args} . --sdist --wheel --outdir ${package_dir}
    tar_base_name_regex="^[^-]+-[^-]+\+[^-]+" # "name-version+build"
fi

wheel_file=$(ls ${package_dir}/*.whl)
base_name=$(basename ${wheel_file} .whl)
tar_base_name=$(echo ${base_name} | grep -oP ${tar_base_name_regex})

if [[ "${skip_doc_build}" == "1" ]]
then
    echo "Skipping documentation build during Quark packaging. Only wheel a file will be generated!"
else
    # TODO: Remove the /etc/apt/sources.list.d hack
    #       W: GPG error: http://compute-artifactory.amd.com/artifactory/list/rocm-osdb-22.04-deb compute-rocm-rel-6.3
    #       InRelease: The following signatures couldn't be verified because the public key is not available: NO_PUBKEY AC344D255E48C714
    # if-guard not `||`/`&&`: left-associative precedence would run the trailing
    # `mv .bkp` even when zip is present and the backup dir is absent, tripping `set -e`.
    # No `sudo` -- the amd_quark docker runs as root and the cpu image lacks `sudo`.
    if ! zip --version >/dev/null 2>&1; then
        mv /etc/apt/sources.list.d/ /etc/apt/sources.list.d.bkp
        apt-get update
        apt-get install -y zip
        mv /etc/apt/sources.list.d.bkp /etc/apt/sources.list.d
    fi

    echo "Compiling Sphinx documentation..."
    # Pass the just-built wheel dir (${package_dir_abs}) so the docs build reuses
    # it for its quark install instead of rebuilding from source -- avoids a
    # redundant build and, for the universal cell, a second +torch-tagged wheel
    # colliding with the bare one.
    (cd docs && ./build_docs_with_conda.sh ${python_version} ${workspace_root_dir} ${onnxruntime_version} ${torch_version} ${transformers_version} ${accelerator_version} ${package_dir_abs})
    echo "Documentation build succeeded..."

    target_dir=${tar_base_name}
    mkdir -p ${target_dir}

    echo "Copying wheel package..."
    cp -v ${package_dir}/*.whl ${target_dir}/

    echo "Copying examples directory..."
    cp -rv examples LICENSE ${target_dir}/
    cp -v docs/source/readme_for_zip.md ${target_dir}/README.md

    temp_doc_dir="_docs_build/"
    mkdir -p ${target_dir}/docs/source
    cp -rv ${temp_doc_dir}* ${target_dir}/docs/
    if [ -n "${QUARK_RELEASE}" ]; then
        echo "Removing internal directories for release package..."
        find "${target_dir}" -type d -name 'internal*' -print -exec rm -r {} +
    fi

    echo "Creating tar package..."
    final_tar_path="${target_dir}.zip"
    zip -r ${final_tar_path} ${target_dir}
    echo "The tar package has been created: ${final_tar_path}"

    rm -rf ${target_dir}
    rm -rf ${temp_doc_dir}
fi
