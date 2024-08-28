#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from pathlib import Path
from typing import Any, List
import torch
from torch.utils.cpp_extension import load
import os
import time
import platform
from quark.shares.utils.log import ScreenLogger
import onnxruntime as ort
import shutil
from packaging import version

logger = ScreenLogger(__name__)
path = Path(__file__).parent


def compile_vai_q_onnx_kernel(kernel_name: str, compile_dir: str, extra_cuda_cflags: List[str],
                              extra_cflags: List[str]) -> Any:
    try:
        load(name=kernel_name,
             sources=[
                 str(path / "src/custom_op_library.cc"),
                 str(path / "src/custom_op_qdq.cc"),
                 str(path / "src/custom_op_in.cc"),
                 str(path / "src/custom_op_bfp.cc"),
                 str(path / "src/custom_op_lstm.cc"),
                 str(path / "src/bfp/cpu/bfp.cc"),
                 str(path / "src/bfp/cpu/bfp_kernel.cc"),
                 str(path / "src/bfp/cpu/nndct_cpu_math.cc"),
                 str(path / "src/bfp/cpu/nndct_fix_kernels_cpu.cc"),
             ],
             build_directory=compile_dir,
             extra_cuda_cflags=extra_cuda_cflags,
             extra_cflags=extra_cflags,
             verbose=True)
    except Exception as e:
        if type(e) == ImportError:
            logger.info("custom op lib compile succuess")
        else:
            logger.error("custom op lib compile error\n" + str(e) + "\n\nPlease check .")
    return None


def is_onnxruntime_version_greater_than(target_version: str) -> bool:
    current_version = ort.__version__
    return version.parse(current_version) > version.parse(target_version)


def get_platform_lib_name() -> str:
    if platform.system().lower() == 'windows':
        lib_name = "libvai_custom_op.lib"
    else:
        lib_name = "libvai_custom_op.so"
    return lib_name


def compile_custom_op() -> None:
    logger.info("custom op compilation check start.")
    is_cuda_runtime = 1
    if torch.version.cuda:
        is_cuda_runtime = 1
    else:
        is_cuda_runtime = 0

    is_python_module = True

    if is_onnxruntime_version_greater_than("1.17.0"):
        ort_include = "/include/onnxruntime-1.17.0/onnxruntime"
    else:
        ort_include = "/include/onnxruntime-1.15.0/onnxruntime"
    start_time = time.time()
    extra_cflags = []
    include_path_prefix = "-I" + str(path)
    extra_cflags.append(include_path_prefix + "/include")
    extra_cflags.append(include_path_prefix + "/src/in/cpu")
    extra_cflags.append(include_path_prefix + "/src/qdq/cpu")
    extra_cflags.append(include_path_prefix + "/src/lstm/cpu")
    extra_cflags.append(include_path_prefix + ort_include)
    extra_cflags.append(include_path_prefix + ort_include + "/core/session")
    extra_cflags.append(include_path_prefix + "/include/gsl-4.0.0")

    extra_cuda_cflags: List[str] = []
    custom_op_name = "libvai_custom_op"
    compile_dir = str(path / "build")
    if not os.path.exists(compile_dir):
        os.makedirs(compile_dir)
    platform_lib_name = get_platform_lib_name()
    custom_op_ext = compile_vai_q_onnx_kernel(custom_op_name, str(compile_dir), extra_cuda_cflags, extra_cflags)
    shutil.copyfile(compile_dir + "/" + platform_lib_name, str(path) + "/" + platform_lib_name)
    end_time = time.time()
    execution_time = end_time - start_time
    logger.info(
        "custom op compilation is already complete. Ending the custom op kernel compilation check. Total time: {:.4f} seconds"
        .format(execution_time))


compile_custom_op()
