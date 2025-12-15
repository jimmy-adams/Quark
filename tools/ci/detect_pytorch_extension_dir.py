#!/usr/bin/env python3
#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Script to detect extension_subdir based on Python version and PyTorch GPU support
# Returns extension_subdir in the format: py<major><minor>_cu<cuda_major><cuda_minor> or py<major><minor>_cpu

import platform
import sys

import torch

py_ver = sys.version_info
py_str = f"{py_ver.major}{py_ver.minor}"

cuda_ver = torch.version.cuda if hasattr(torch.version, "cuda") and torch.version.cuda else ""
hip_ver = torch.version.hip if hasattr(torch.version, "hip") and torch.version.hip else ""

if cuda_ver and cuda_ver != "":
    parts = cuda_ver.split(".")
    if len(parts) >= 2:
        ext_subdir = f"py{py_str}_cu{parts[0]}{parts[1]}"
    else:
        ext_subdir = f"py{py_str}_cpu"
elif hip_ver and hip_ver != "":
    # TODO: Temporarily treat HIP as CPU for Windows (Quark does not support ROCm yet)
    if platform.system().lower() == "windows":
        ext_subdir = f"py{py_str}_cpu"
    else:
        # TODO: Temporarily treat HIP as CPU on Linux. It seems `py<major><minor>_hip_cpu` is used for HIP on Linux (very odd)
        ext_subdir = f"py{py_str}_cpu"
else:
    ext_subdir = f"py{py_str}_cpu"

print(ext_subdir)
