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


def compile_vai_custom_op_cpu(kernel_name: str, compile_dir: str, extra_cuda_cflags: List[str],
                              extra_cflags: List[str]) -> Any:
    try:
        sources_list = [
            str(path / "src/custom_op_library.cc"),
            str(path / "src/custom_op_qdq.cc"),
            str(path / "src/custom_op_in.cc"),
            str(path / "src/custom_op_bfp.cc"),
            str(path / "src/custom_op_lstm.cc"),
            str(path / "src/bfp/cpu/bfp.cc"),
            str(path / "src/bfp/cpu/bfp_kernel.cc"),
            str(path / "src/bfp/cpu/nndct_cpu_math.cc"),
            str(path / "src/bfp/cpu/nndct_fix_kernels_cpu.cc"),
        ]
        if '-DTORCH_OP' in extra_cflags:
            sources_list.append(str(path / "src/torch_op_bfp.cc"))
        load(name=kernel_name,
             sources=sources_list,
             build_directory=compile_dir,
             extra_cuda_cflags=extra_cuda_cflags,
             extra_cflags=extra_cflags,
             extra_include_paths=[str(path / "include")],
             verbose=False)
    except Exception as e:
        if type(e) == ImportError:
            logger.info("custom op lib load succuess")
            print("custom_op lib load succuess")
        else:
            logger.error("custom op lib compile error\n" + str(e) + "\n\nPlease check .")
    return None


def compile_vai_custom_op_cuda(kernel_name: str, compile_dir: str, extra_cuda_cflags: List[str],
                               extra_cflags: List[str]) -> Any:
    extra_cflags.append("-DUSE_CUDA")
    extra_cuda_cflags.append("-DUSE_CUDA")
    try:
        sources_list = [
            str(path / "src/custom_op_library.cc"),
            str(path / "src/custom_op_qdq.cc"),
            str(path / "src/custom_op_in.cc"),
            str(path / "src/custom_op_bfp.cc"),
            str(path / "src/custom_op_lstm.cc"),
            str(path / "src/bfp/cuda/bfp.cc"),
            str(path / "src/bfp/cuda/bfp_kernel.cu"),
            str(path / "src/bfp/cuda/nndct_cu_utils.cc"),
            str(path / "src/bfp/cuda/nndct_cuda_math.cu"),
            str(path / "src/bfp/cuda/nndct_fix_kernels.cu"),
        ]
        if '-DTORCH_OP' in extra_cflags:
            sources_list.append(str(path / "src/torch_op_bfp.cc"))
        load(name=kernel_name,
             sources=sources_list,
             build_directory=compile_dir,
             extra_cuda_cflags=extra_cuda_cflags,
             extra_cflags=extra_cflags,
             extra_include_paths=[str(path / "include")],
             verbose=False)
    except Exception as e:
        if type(e) == ImportError:
            logger.info("custom op lib load succuess")
            print("custom_op cuda lib load succuess")
        else:
            logger.error("custom op lib compile error\n" + str(e) + "\n\nPlease check .")
    return None


def is_onnxruntime_version_greater_than(target_version: str) -> bool:
    current_version = ort.__version__
    return version.parse(current_version) > version.parse(target_version)


def get_platform_lib_name(device: str = "cpu") -> str:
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
    if platform.system().lower() == 'linux':
        extra_cflags.append("-DTORCH_OP")

    extra_cuda_cflags: List[str] = []
    custom_op_name = "libvai_custom_op"
    compile_dir = str(path / "build")
    if not os.path.exists(compile_dir):
        os.makedirs(compile_dir)
    try:
        platform_lib_name = get_platform_lib_name("cpu")
        custom_op_ext = compile_vai_custom_op_cpu(custom_op_name, str(compile_dir), extra_cuda_cflags, extra_cflags)
        shutil.copyfile(compile_dir + "/" + platform_lib_name, str(path) + "/" + platform_lib_name)
        logger.info("onnx custom_op so build directory " + compile_dir)
        if torch.cuda.is_available():
            platform_lib_name = get_platform_lib_name("cuda")
            custom_op_name += "_cuda"
            compile_dir = str(path / "build_cuda")
            if not os.path.exists(compile_dir):
                os.makedirs(compile_dir)
            custom_op_ext = compile_vai_custom_op_cuda(custom_op_name, str(compile_dir), extra_cuda_cflags,
                                                       extra_cflags)
            shutil.copyfile(compile_dir + "/" + platform_lib_name, str(path) + "/" + platform_lib_name)
            logger.info("onnx custom_op_cuda so build directory " + compile_dir)
    except Exception as e:
        logger.warning("compiler onnx custom op failed: {e}")

    end_time = time.time()
    execution_time = end_time - start_time
    logger.info(
        "custom op compilation is already complete. Ending the custom op kernel compilation check. Total time: {:.4f} seconds"
        .format(execution_time))


compile_custom_op()
