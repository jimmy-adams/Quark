#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import os
import platform

from quark.shares.utils.log import ScreenLogger

logger = ScreenLogger(__name__)

try:
    from .build_vai_custom_op import compile_custom_op
except:
    pass  # TODO: warn that the compilation failed

# Build for which device
_DEVICE_SUFFIX = 'DEVICE_SED_MASK'

# Copied from custom_op_library.cc
_COP_DOMAIN = "com.vai.quantize"
_COP_VERSION = 1


def get_library_path(device: str = "cpu") -> str:
    assert device in ["cpu", "CPU", "cuda", "CUDA", "rocm",
                      "ROCM"], "Valid devices are cpu/CPU or cuda/CUDA or rocm/ROCM, default is cpu."

    if device == "cuda" or device == "CUDA":
        if platform.system().lower() == 'windows':
            lib_name = "vai_custom_op_cuda.dll"
        else:
            lib_name = "libvai_custom_op_cuda.so"
    elif device == "rocm" or device == "ROCM":
        if platform.system().lower() == 'windows':
            lib_name = "vai_custom_op_rocm.dll"
        else:
            lib_name = "libvai_custom_op_rocm.so"
    else:
        if platform.system().lower() == 'windows':
            lib_name = "vai_custom_op.dll"
        else:
            lib_name = "libvai_custom_op.so"

    dir_path = os.path.dirname(__file__)
    lib_path = os.path.join(dir_path, lib_name)
    if not os.path.exists(lib_path):
        logger.warning(f"Lib {lib_path} does NOT exist, may had not been compiled.")

    return lib_path
