#!/bin/bash

#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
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

skip_doc_build=${8:-"0"}

echo "Building Quark wheel package and saving into ${package_dir} (current dir `pwd`)..."
# protobuf-protoc-bin / mypy-protobuf are PEP 517 build-system requires (see
# pyproject.toml); we build with --no-isolation below so they must be present
# in the active env.
pip install build setuptools wheel "protobuf-protoc-bin==31.1" mypy-protobuf

if [[ -n "${QUARK_RELEASE}" && ( "${QUARK_RELEASE}" == "1" || "${QUARK_RELEASE,,}" == "true" || "${QUARK_RELEASE,,}" == "yes" ) ]]; then
    echo "Building release wheel..."

    QUARK_RELEASE=${QUARK_RELEASE} python -m build --no-isolation . --sdist --wheel --outdir ${package_dir}
    tar_base_name_regex="^[^-]+-[^-]+" # "name-version"
elif [[ -n "${QUARK_NIGHTLY}" && ( "${QUARK_NIGHTLY}" == "1" || "${QUARK_NIGHTLY,,}" == "true" || "${QUARK_NIGHTLY,,}" == "yes" ) ]]; then
    echo "Building nightly wheel..."
    QUARK_NIGHTLY=${QUARK_NIGHTLY} python -m build --no-isolation . --sdist --wheel --outdir ${package_dir}
    tar_base_name_regex="^[^-]+-[^-]+" # "name-version"
else
    echo "Building regular wheel..."
    python -m build --no-isolation . --sdist --wheel --outdir ${package_dir}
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
    zip --version || mv /etc/apt/sources.list.d/ /etc/apt/sources.list.d.bkp && sudo apt-get update && sudo apt-get install -y zip && mv /etc/apt/sources.list.d.bkp /etc/apt/sources.list.d

    echo "Compiling Sphinx documentation..."
    (cd docs && ./build_docs_with_conda.sh ${python_version} ${workspace_root_dir} ${onnxruntime_version} ${torch_version} ${transformers_version} ${accelerator_version})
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
