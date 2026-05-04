#!/usr/bin/env python3
#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Script to detect extension_subdir based on Python version and PyTorch GPU support
# Returns extension_subdir in the format: py<major><minor>_cu<cuda_major><cuda_minor> or py<major><minor>_cpu

import platform
import sys

import torch


def detect_pytorch_extension_dir() -> str:
    """Detect PyTorch extension subdirectory based on Python version and GPU support.

    Returns:
        Extension subdirectory string in format:
        - py<major><minor>_cu<cuda_major><cuda_minor> for CUDA
        - py<major><minor>_cpu for CPU-only or HIP (temporary)

    Examples:
        >>> detect_pytorch_extension_dir()  # Python 3.11 with CUDA 12.1
        'py311_cu121'
        >>> detect_pytorch_extension_dir()  # Python 3.10 CPU-only
        'py310_cpu'

    Notes:
        - cuda_ver and hip_ver are None when version is not available or empty string
        - CUDA takes priority over HIP when both are present
    """

    py_ver = sys.version_info
    py_str = f"{py_ver.major}{py_ver.minor}"

    # Get CUDA version, treating empty string and missing attribute as None
    cuda_ver = None
    if hasattr(torch.version, "cuda") and torch.version.cuda and torch.version.cuda != "":
        cuda_ver = torch.version.cuda

    # Get HIP version, treating empty string and missing attribute as None
    hip_ver = None
    if hasattr(torch.version, "hip") and torch.version.hip and torch.version.hip != "":
        hip_ver = torch.version.hip

    if cuda_ver is not None:
        parts = cuda_ver.split(".")
        if len(parts) >= 2:
            ext_subdir = f"py{py_str}_cu{parts[0]}{parts[1]}"
        else:
            ext_subdir = f"py{py_str}_cpu"
    elif hip_ver is not None:
        # TODO: Temporarily treat HIP as CPU for Windows (Quark does not support ROCm yet)
        if platform.system().lower() == "windows":
            ext_subdir = f"py{py_str}_cpu"
        else:
            # TODO: Temporarily treat HIP as CPU on Linux. It seems `py<major><minor>_hip_cpu` is used for HIP on Linux (very odd)
            ext_subdir = f"py{py_str}_cpu"
    else:
        ext_subdir = f"py{py_str}_cpu"

    return ext_subdir


def main() -> None:
    """Main entry point when script is run directly."""
    ext_subdir = detect_pytorch_extension_dir()
    print(ext_subdir)


if __name__ == "__main__":
    main()
