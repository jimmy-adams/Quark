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

skip_doc_build=${8:-"0"}

build_universal=${9:-"0"}

# Platform tag for auditwheel repair (e.g. manylinux_2_28_x86_64), set when
# building inside the pytorch/manylinux2_28-builder image so the linux_x86_64
# wheel is retagged for broad-distro portability; empty (Windows / local) ->
# no repair. The build runs in the active conda env (the workspace's torch/ort
# were installed by set_conda before this script), so manylinux compliance
# comes from the image's old-glibc system toolchain + auditwheel, not a
# dedicated interpreter.
platform_tag=${10:-""}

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

# manylinux wheels (platform_tag set) compile inside the manylinux2_28-builder
# image, whose gcc-toolset links the C++ runtime DYNAMICALLY. The extension then
# references that toolset's libstdc++ symbol versions (e.g. GLIBCXX_3.4.32 from
# gcc-toolset-13), which exceed the manylinux_2_28 baseline (GLIBCXX_3.4.25) and
# make `auditwheel repair` fail with "too-recent versioned symbols" -- and this
# floats with whatever gcc-toolset the (rebuilt) base image happens to ship.
# Statically linking libstdc++/libgcc embeds those symbols into the .so so it
# only dynamically depends on base glibc, keeping it manylinux_2_28-compliant
# regardless of the toolset version baked into the build image. The universal
# (py3-none-any) wheel carries no _C, so this is a no-op there.
if [[ -n "${platform_tag}" ]]; then
    export LDFLAGS="${LDFLAGS:+${LDFLAGS} }-static-libstdc++ -static-libgcc"
    echo "manylinux build (platform_tag=${platform_tag}): statically linking C++ runtime, LDFLAGS=${LDFLAGS}"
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

# `python -m build` tags native wheels linux_x86_64, which PyPI rejects and pip
# won't treat as portable. auditwheel "repairs" the wheel to a manylinux tag
# (${platform_tag}): it checks the binary's glibc/symbol deps stay within that
# baseline, rewrites the platform tag, and vendors non-excluded shared libs in.
# We exclude libtorch/libc10 and the ONNX custom-op's ORT symbols -- both are
# runtime deps (torch/lib, already-loaded onnxruntime), so vendoring them would
# just add a second, divergent copy. Pure-python wheels skip this (no native code).
if [[ -n "${platform_tag}" && "${wheel_file}" != *-py3-none-any.whl ]]; then
    # auditwheel + patchelf aren't in the conda quark-env (it carries only
    # build deps), so install them on demand for the repair.
    pip install auditwheel patchelf
    audit_excludes=(--exclude 'libtorch*' --exclude 'libc10*' --exclude 'libonnxruntime*')
    case "${accelerator_version%%-*}" in
        rocm) audit_excludes+=(--exclude 'libamdhip64*' --exclude 'libhsa-runtime64*' --exclude 'libelf*') ;;
        cuda) audit_excludes+=(--exclude 'libcuda*' --exclude 'libcudart*' --exclude 'libcublas*' --exclude 'libcudnn*' --exclude 'libnvrtc*' --exclude 'libnvjitlink*') ;;
    esac
    echo "Running auditwheel repair -> ${platform_tag} (excludes: ${audit_excludes[*]})"
    repaired_dir=$(mktemp -d -p "${package_dir}" auditwheel.XXXXXX)
    # --only-plat: emit exactly ${platform_tag} instead of auditwheel's default dual
    # tag (detected-lower-floor + requested), keeping the filename consistent
    # with torch's manylinux_2_28 wheels.
    auditwheel repair --only-plat --plat "${platform_tag}" "${audit_excludes[@]}" -w "${repaired_dir}" "${wheel_file}"
    repaired_wheel=$(ls "${repaired_dir}"/*.whl 2>/dev/null | head -1)
    if [[ -z "${repaired_wheel}" ]]; then
        echo "ERROR: auditwheel repair produced no wheel under ${repaired_dir}" >&2
        exit 1
    fi
    rm -f "${wheel_file}"
    mv "${repaired_wheel}" "${package_dir}/"
    rm -rf "${repaired_dir}"
    wheel_file=$(ls ${package_dir}/*.whl)
    base_name=$(basename ${wheel_file} .whl)
    tar_base_name=$(echo ${base_name} | grep -oP ${tar_base_name_regex})
    echo "Repaired manylinux wheel: ${wheel_file}"
fi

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

    # Install the just-built wheel (the auditwheel-repaired manylinux wheel, or
    # the py3-none-any universal wheel) so Sphinx autoapi/autodoc can import
    # quark -- the conda env carries torch even for the torch-less universal
    # wheel -- then build docs in this same conda env. Installing the built
    # wheel rather than re-running ``python -m build`` keeps ${package_dir}
    # holding only that wheel -- a rebuild would drop a second, differently
    # tagged wheel and the later wheel-filename glob could pick the wrong one.
    # The subshell isolates build_docs.sh's directory changes so ${package_dir}
    # stays relative-safe.
    echo "Compiling Sphinx documentation..."
    pip uninstall -y amd-quark amd-quark-nightly || true
    pip install "${package_dir}"/*.whl
    (cd "${workspace_root_dir}" && source ./docs/build_docs.sh)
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
