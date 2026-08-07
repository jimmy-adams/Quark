#!/bin/bash

#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# install_torch.sh - install PyTorch + torchvision for a given accelerator
#
# The supported (accelerator, torch) combinations mirror what upstream
# actually publishes on https://download.pytorch.org/whl/<slug>/torch.
# Keep the version lists below in sync with install_torch.ps1.
#

set -e
THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${THIS_DIR}/utils.sh"
configure_ci_verbose

# Map a torch version (e.g. "2.9.1") to its lockstep torchvision pin
# (e.g. "0.24.1"). Echoes the empty string for unknown torch versions so
# callers can detect the failure.
_torch_to_torchvision() {
    case "$1" in
        2.0.0)  echo "0.15.1" ;;
        2.0.1)  echo "0.15.2" ;;
        2.1.0)  echo "0.16.0" ;;
        2.1.1)  echo "0.16.1" ;;
        2.1.2)  echo "0.16.2" ;;
        2.2.0)  echo "0.17.0" ;;
        2.2.1)  echo "0.17.1" ;;
        2.2.2)  echo "0.17.2" ;;
        2.3.0)  echo "0.18.0" ;;
        2.3.1)  echo "0.18.1" ;;
        2.4.0)  echo "0.19.0" ;;
        2.4.1)  echo "0.19.1" ;;
        2.5.0)  echo "0.20.0" ;;
        2.5.1)  echo "0.20.1" ;;
        2.6.0)  echo "0.21.0" ;;
        2.7.0)  echo "0.22.0" ;;
        2.7.1)  echo "0.22.1" ;;
        2.8.0)  echo "0.23.0" ;;
        2.9.0)  echo "0.24.0" ;;
        2.9.1)  echo "0.24.1" ;;
        2.10.0) echo "0.25.0" ;;
        2.11.0) echo "0.26.0" ;;
        2.12.0) echo "0.27.0" ;;
        2.12.1) echo "0.27.1" ;;
        2.13.0) echo "0.28.0" ;;
        *)      echo "" ;;
    esac
}

install_torch() {
    torch_version=${1}       # e.g., 2.9.0 / 2.10 / 2.10.0
    accelerator_version=${2} # e.g., cpu, cuda-12.8.1, rocm-7.1
    conda_env_name=${3}      # optional: conda env to activate
    workspace_root_dir=${4}  # optional: HOME override

    echo "Installing PyTorch ${torch_version} for ${accelerator_version}..."

    if [[ -n ${workspace_root_dir} && ${workspace_root_dir} != "" ]]; then
        export HOME=${workspace_root_dir}
        source ~/.bashrc
    fi

    if [[ -n ${conda_env_name} && ${conda_env_name} != "" ]]; then
        echo "Activating conda environment ${conda_env_name}..."
        conda activate ${conda_env_name}
    fi

    # Resolve accelerator -> (index slug, supported torch versions).
    # Patterns accept an optional patch suffix (e.g. cuda-12.8.1) to match
    # the canonical form used in docker_image_mapping.yaml.
    local accel_lower="${accelerator_version,,}"
    local index_slug=""
    local supported_torch=""

    case "${accel_lower}" in
        cpu)
            index_slug="cpu"
            supported_torch="2.0.0 2.0.1 2.1.0 2.1.1 2.1.2 2.2.0 2.2.1 2.2.2 2.3.0 2.3.1 2.4.0 2.4.1 2.5.0 2.5.1 2.6.0 2.7.0 2.7.1 2.8.0 2.9.0 2.9.1 2.10.0 2.11.0 2.12.0 2.12.1 2.13.0"
            ;;
        cuda-11.8|cuda-11.8.*)
            index_slug="cu118"
            supported_torch="2.0.0 2.0.1 2.1.0 2.1.1 2.1.2 2.2.0 2.2.1 2.2.2 2.3.0 2.3.1 2.4.0 2.4.1 2.5.0 2.5.1 2.6.0 2.7.0 2.7.1"
            ;;
        cuda-12.6|cuda-12.6.*)
            index_slug="cu126"
            supported_torch="2.6.0 2.7.0 2.7.1 2.8.0 2.9.0 2.9.1 2.10.0 2.11.0 2.12.0 2.12.1 2.13.0"
            ;;
        cuda-12.8|cuda-12.8.*)
            index_slug="cu128"
            supported_torch="2.7.0 2.7.1 2.8.0 2.9.0 2.9.1 2.10.0 2.11.0"
            ;;
        cuda-12.9|cuda-12.9.*)
            index_slug="cu129"
            supported_torch="2.12.1 2.13.0"
            ;;
        cuda-13.0|cuda-13.0.*)
            index_slug="cu130"
            supported_torch="2.9.0 2.9.1 2.10.0 2.11.0 2.12.0 2.12.1 2.13.0"
            ;;
        cuda-13.2|cuda-13.2.*)
            index_slug="cu132"
            supported_torch="2.13.0"
            ;;
        rocm-6.4|rocm-6.4.*)
            index_slug="rocm6.4"
            supported_torch="2.8.0 2.9.0 2.9.1"
            ;;
        rocm-7.0|rocm-7.0.*)
            index_slug="rocm7.0"
            supported_torch="2.10.0"
            ;;
        rocm-7.1|rocm-7.1.*)
            index_slug="rocm7.1"
            supported_torch="2.10.0 2.11.0 2.12.0 2.12.1 2.13.0"
            ;;
        rocm-7.2|rocm-7.2.*)
            index_slug="rocm7.2"
            supported_torch="2.11.0 2.12.0 2.12.1 2.13.0"
            ;;
        *)
            echo "Invalid accelerator version ${accelerator_version}"
            echo "Supported: cpu, cuda-11.8, cuda-12.6, cuda-12.8, cuda-12.9, cuda-13.0, cuda-13.2, rocm-6.4, rocm-7.0, rocm-7.1, rocm-7.2"
            exit 1
            ;;
    esac

    # Normalise major.minor torch shorthands (e.g. "2.10") to major.minor.0
    # so they line up with what upstream publishes (e.g. "2.10.0").
    local resolved_torch="${torch_version}"
    if [[ "${resolved_torch}" =~ ^[0-9]+\.[0-9]+$ ]]; then
        resolved_torch="${resolved_torch}.0"
    fi

    if [[ ! " ${supported_torch} " =~ " ${resolved_torch} " ]]; then
        echo "Invalid pytorch version ${torch_version} for ${accelerator_version}"
        echo "Supported torch versions on ${index_slug}: ${supported_torch}"
        exit 1
    fi

    local torchvision_version
    torchvision_version="$(_torch_to_torchvision "${resolved_torch}")"
    if [[ -z "${torchvision_version}" ]]; then
        echo "No torchvision pin known for torch ${resolved_torch}"
        exit 1
    fi

    echo "Installing PyTorch for ${accelerator_version} (torch=${resolved_torch}, torchvision=${torchvision_version}, index=${index_slug})"
    pip install "torch==${resolved_torch}" "torchvision==${torchvision_version}" \
        --index-url "https://download.pytorch.org/whl/${index_slug}"
}
