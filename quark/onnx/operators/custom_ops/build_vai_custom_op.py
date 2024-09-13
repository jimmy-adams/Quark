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
import logging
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
        logger.info("Starting custom_op compilation")
        load(name=kernel_name,
             sources=sources_list,
             build_directory=compile_dir,
             extra_cuda_cflags=extra_cuda_cflags,
             extra_cflags=extra_cflags,
             extra_include_paths=[str(path / "include")],
             verbose=False)
        logger.info("Custom_op compile success")
    except Exception as e:
        if isinstance(e, ImportError):
            logger.info("Custom_op compile success")
        else:
            logger.error("Custom_op compile error:" + str(e))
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
        logger.info("Starting custom_op_cuda compilation")
        load(name=kernel_name,
             sources=sources_list,
             build_directory=compile_dir,
             extra_cuda_cflags=extra_cuda_cflags,
             extra_cflags=extra_cflags,
             extra_include_paths=[str(path / "include")],
             verbose=False)
        logger.info("Custom_op_cuda compile success")
    except Exception as e:
        logger.warning("Custom_op_cuda compile warning:" + str(e) + ", the custom_op will run on cpu")
        logger.warning("Please check if the CUDA environment variables are set incorrectly.")
    return None


def is_onnxruntime_version_greater_equal_than(target_version: str) -> bool:
    current_version = ort.__version__
    return version.parse(current_version) >= version.parse(target_version)


def get_platform_lib_name(device: str = "cpu") -> str:
    assert device in ["cpu", "CPU", "cuda", "CUDA", "rocm",
                      "ROCM"], "Valid devices are cpu/CPU or cuda/CUDA or rocm/ROCM, default is cpu."

    if device == "cuda" or device == "CUDA":
        if platform.system().lower() == 'windows':
            lib_name = "libvai_custom_op_cuda.pyd"
        else:
            lib_name = "libvai_custom_op_cuda.so"
    elif device == "rocm" or device == "ROCM":
        if platform.system().lower() == 'windows':
            lib_name = "libvai_custom_op_rocm.pyd"
        else:
            lib_name = "libvai_custom_op_rocm.so"
    else:
        if platform.system().lower() == 'windows':
            lib_name = "libvai_custom_op.pyd"
        else:
            lib_name = "libvai_custom_op.so"
    return lib_name


def compile_custom_op() -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    logger.info("Custom Op compilation start.")

    if is_onnxruntime_version_greater_equal_than("1.17.0"):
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
    elif platform.system().lower() == 'windows':
        extra_cflags.append("-DTORCH_OP")
        extra_cflags.append("-DORT_DLL_IMPORT")

    extra_cuda_cflags: List[str] = []
    custom_op_name = "libvai_custom_op"
    compile_dir = str(path / "build")
    if not os.path.exists(compile_dir):
        os.makedirs(compile_dir)
    try:
        # Generated two dir:build build_cuda
        platform_lib_name = get_platform_lib_name("cpu")
        abs_lib_path = compile_dir + "/" + platform_lib_name
        if not os.path.exists(abs_lib_path):
            custom_op_ext = compile_vai_custom_op_cpu(custom_op_name, str(compile_dir), extra_cuda_cflags, extra_cflags)
        else:
            logger.info("The custom_op already exists.")
            logger.debug("Please reinstall Quark if the source code of custom_op has updated.")
            if torch.version.hip:
                return

        if platform.system().lower() == 'windows':
            shutil.copyfile(compile_dir + "/" + platform_lib_name, str(path) + "/" + "vai_custom_op.dll")
            shutil.copyfile(compile_dir + "/" + platform_lib_name, str(path) + "/" + "vai_custom_op.pyd")
        else:
            shutil.copyfile(compile_dir + "/" + platform_lib_name, str(path) + "/" + platform_lib_name)
        logger.debug("Custom_op compile directory:" + compile_dir)
        # Only on not windows and enable cuda to compile custom_op
        if torch.cuda.is_available() and platform.system().lower() != 'windows':
            platform_lib_name = get_platform_lib_name("cuda")
            custom_op_name += "_cuda"
            compile_dir = str(path / "build_cuda")
            capability = torch.cuda.get_device_capability(0)
            arch_list = f"{capability[0]}.{capability[1]}"
            os.environ['TORCH_CUDA_ARCH_LIST'] = arch_list
            if not os.path.exists(compile_dir):
                os.makedirs(compile_dir)
            abs_lib_path = compile_dir + "/" + platform_lib_name
            if not os.path.exists(abs_lib_path):
                custom_op_ext = compile_vai_custom_op_cuda(custom_op_name, str(compile_dir), extra_cuda_cflags,
                                                           extra_cflags)
            else:
                logger.info("The custom_op_cuda already exists.")
                logger.debug("Please reinstall Quark if the source code of custom_op_cuda has updated.")

            shutil.copyfile(compile_dir + "/" + platform_lib_name, str(path) + "/" + platform_lib_name)
            logger.debug("Custom_op_cuda compile directory:" + compile_dir)
    except Exception as e:
        logger.warning(f"Compile custom_op failed: {e}")

    end_time = time.time()
    execution_time = end_time - start_time
    logger.debug("Ending the custom_op kernel compilation. Total time: {:.4f} seconds".format(execution_time))
    logger.info("Custom Op compilation already complete")


# compile the custom_op
compile_custom_op()
