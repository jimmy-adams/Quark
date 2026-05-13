#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import base64
import glob
import hashlib
import logging
import os
import platform
import site
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch.utils.cpp_extension import _get_build_directory, load

from quark.common.utils.log import ScreenLogger, log_errors
from quark.common.utils.torch_utils import _torch_supports_stable_abi

logger = ScreenLogger(__name__)

path = Path(__file__).parent

folder_name = "lib"

# On torch >= 2.10, ``custom_ops`` is ORT-only and ``custom_ops_torch_legacy``
# is a test-only pybind11 surface; on torch < 2.10 the pybind11 surface ships
# inside ``custom_ops`` via ``-DTORCH_OP``.
ORT_LIBRARY_NAME = "custom_ops"
TORCH_LEGACY_LIBRARY_NAME = "custom_ops_torch_legacy"

library_name = ORT_LIBRARY_NAME


@log_errors
def compile_custom_op_cpu_legacy(
    name: str, build_directory: str | None, extra_cuda_cflags: list[str], extra_cflags: list[str]
) -> None:
    """JIT-compile the CPU ORT custom-ops library; includes pybind11 torch surface iff ``-DTORCH_OP``."""
    extra_cflags.append("-DNO_GPU")  # It has a higher priority than USE_ROCM
    try:
        sources_list = [
            str(path / "src/custom_op_library.cc"),
            str(path / "src/custom_op_qdq.cc"),
            str(path / "src/custom_op_in.cc"),
            str(path / "src/custom_op_bfp.cc"),
            str(path / "src/custom_op_mx.cc"),
            str(path / "src/custom_op_lstm.cc"),
            str(path / "src/bfp/cpu/bfp.cc"),
            str(path / "src/bfp/cpu/bfp_kernel.cc"),
            str(path / "src/mx/cpu/mx.cc"),
            str(path / "src/mx/cpu/mx_kernel.cc"),
        ]
        if "-DTORCH_OP" in extra_cflags:
            sources_list.append(str(path / "src/legacy/torch_ops.cc"))  # pragma: no cover

        logger.info("Start compiling CPU version of custom ops library (JIT fallback).")
        load(
            name=name,
            sources=sources_list,
            build_directory=build_directory,
            extra_cuda_cflags=extra_cuda_cflags,
            extra_cflags=extra_cflags,
            extra_include_paths=[str(path / "include"), str(path / "src")],
            verbose=False,
        )
        logger.info("CPU version of custom ops library compiled successfully (JIT fallback).")
    except Exception as e:
        if isinstance(e, ImportError):
            logger.info("CPU version of custom ops library compiled successfully (JIT fallback).")
        else:
            logger.warning(f"CPU version of custom ops library compilation failed: {str(e)}")
    extra_cflags.remove("-DNO_GPU")  # Restore original cflags


def compile_custom_op_gpu_legacy(
    name: str, build_directory: str | None, extra_cuda_cflags: list[str], extra_cflags: list[str]
) -> None:
    """JIT-compile the GPU ORT custom-ops library; includes pybind11 torch surface iff ``-DTORCH_OP``."""
    if torch.version.hip:
        pass  # The macro USE_ROCM will be added by cpp_extension automaically
    else:
        extra_cflags.append("-DUSE_CUDA")
        extra_cuda_cflags.append("-DUSE_CUDA")
    try:
        sources_list = [
            str(path / "src/custom_op_library.cc"),
            str(path / "src/custom_op_qdq.cc"),
            str(path / "src/qdq/cuda/quantize_linear.cu"),
            str(path / "src/custom_op_in.cc"),
            str(path / "src/custom_op_bfp.cc"),
            str(path / "src/custom_op_mx.cc"),
            str(path / "src/custom_op_lstm.cc"),
            str(path / "src/bfp/cuda/bfp.cc"),
            str(path / "src/bfp/cuda/bfp_kernel.cu"),
            str(path / "src/mx/cuda/mx.cc"),
            str(path / "src/mx/cuda/mx_kernel.cu"),
        ]
        if "-DTORCH_OP" in extra_cflags:
            sources_list.append(str(path / "src/legacy/torch_ops.cc"))  # pragma: no cover
        logger.info("Start compiling GPU version of custom ops library (JIT fallback).")
        load(
            name=name,
            sources=sources_list,
            build_directory=build_directory,
            extra_cuda_cflags=extra_cuda_cflags,
            extra_cflags=extra_cflags,
            extra_include_paths=[str(path / "include"), str(path / "src")],
            verbose=False,
        )
        logger.info("GPU version of custom ops library compiled successfully (JIT fallback).")
    except Exception as e:
        logger.warning(
            "GPU version of custom ops library compilation failed:"
            + str(e)
            + ", the custom ops can only run on the CPU."
        )
        logger.warning("Please check if the GPU environment variables are set correctly.")


@log_errors
def compile_custom_op_cpu_torch_legacy(
    name: str, build_directory: str | None, extra_cuda_cflags: list[str], extra_cflags: list[str]
) -> None:
    """Build the CPU half of the test-only ``libcustom_ops_torch_legacy``: pybind11 + raw kernels, no ORT glue."""
    extra_cflags.append("-DNO_GPU")
    try:
        sources_list = [
            str(path / "src/legacy/torch_ops.cc"),
            str(path / "src/bfp/cpu/bfp_kernel.cc"),
            str(path / "src/mx/cpu/mx_kernel.cc"),
        ]
        logger.info("Start compiling CPU version of torch-legacy custom ops library (JIT fallback).")
        load(
            name=name,
            sources=sources_list,
            build_directory=build_directory,
            extra_cuda_cflags=extra_cuda_cflags,
            extra_cflags=extra_cflags,
            extra_include_paths=[str(path / "include"), str(path / "src")],
            verbose=False,
        )
        logger.info("CPU version of torch-legacy custom ops library compiled successfully (JIT fallback).")
    except Exception as e:
        if isinstance(e, ImportError):
            logger.info("CPU version of torch-legacy custom ops library compiled successfully (JIT fallback).")
        else:
            logger.warning(f"CPU version of torch-legacy custom ops library compilation failed: {str(e)}")
    extra_cflags.remove("-DNO_GPU")


def compile_custom_op_gpu_torch_legacy(
    name: str, build_directory: str | None, extra_cuda_cflags: list[str], extra_cflags: list[str]
) -> None:
    """Build the GPU half of the test-only ``libcustom_ops_torch_legacy``: CUDA kernels + pybind11, no ORT glue."""
    if torch.version.hip:
        pass
    else:
        extra_cflags.append("-DUSE_CUDA")
        extra_cuda_cflags.append("-DUSE_CUDA")
    try:
        sources_list = [
            str(path / "src/legacy/torch_ops.cc"),
            str(path / "src/bfp/cuda/bfp_kernel.cu"),
            str(path / "src/mx/cuda/mx_kernel.cu"),
        ]
        logger.info("Start compiling GPU version of torch-legacy custom ops library (JIT fallback).")
        load(
            name=name,
            sources=sources_list,
            build_directory=build_directory,
            extra_cuda_cflags=extra_cuda_cflags,
            extra_cflags=extra_cflags,
            extra_include_paths=[str(path / "include"), str(path / "src")],
            verbose=False,
        )
        logger.info("GPU version of torch-legacy custom ops library compiled successfully (JIT fallback).")
    except Exception as e:
        logger.warning(
            "GPU version of torch-legacy custom ops library compilation failed:"
            + str(e)
            + ", the custom ops can only run on the CPU."
        )


# Backward-compatible aliases.
compile_custom_op_cpu = compile_custom_op_cpu_legacy
compile_custom_op_gpu = compile_custom_op_gpu_legacy


def get_platform_lib_name(device: str = "CPU", lib: str = ORT_LIBRARY_NAME) -> Any:
    """Get library names for different platforms.
    :param device: The target device for the build
    :param lib: The base library name (``custom_ops`` or ``custom_ops_torch_legacy``)
    :return the file name and extension of the library
    """
    assert device in ["cpu", "CPU", "gpu", "GPU", "rocm", "ROCM", "cuda", "CUDA"], (
        "Valid devices are cpu/CPU, gpu/GPU, rocm/ROCM, and cuda/CUDA, default is cpu."
    )

    if device.lower() == "cpu":
        lib_name = lib
    else:
        lib_name = lib + "_gpu"

    if platform.system().lower() == "windows":
        file_name = lib_name
        ext_name = ".dll"
    else:
        file_name = "lib" + lib_name
        ext_name = ".so"

    return file_name, ext_name


def get_library_path(device: str = "CPU", lib: str = ORT_LIBRARY_NAME) -> str:
    """Get the complete path of a library based on the specified device.

    :param device: The target device
    :param lib: The base library name (``custom_ops`` or ``custom_ops_torch_legacy``)
    :return the complete path of the library
    """
    verbose_flag = False
    lib_path = _get_build_directory(lib, verbose_flag)

    file_name, ext_name = get_platform_lib_name(device, lib=lib)

    abs_lib_path = os.path.join(lib_path, file_name + ext_name)
    if not os.path.exists(abs_lib_path):
        logger.warning(f"The custom ops library {abs_lib_path} does NOT exist.")

    return abs_lib_path


def get_legacy_torch_library_path(device: str = "CPU") -> str:
    """Path of the test-only torch pybind11 lib; on torch < 2.10 the surface lives in :func:`get_library_path`."""
    return get_library_path(device, lib=TORCH_LEGACY_LIBRARY_NAME)


def handle_generated_files(build_dir: str, abs_lib_path: str, file_name: str, ext_name: str) -> None:
    """Handling the generated files. The extension of the generated library file (on Windows)
    is "pyd", we need to change it to "dll" so that it can be registered to onnxruntime.
    Other intermediate files must be removed to ensure that there are no file residues during
    uninstallation, but note that the generated "so" file (on Linux) should be retained.
    :param build_dir: The build directory which has all the generated files
    :param abs_lib_path: The complete path of library file got by get_library_path
    :param file_name: The name of the library file got by get_platform_lib_name
    :param ext_name: The extension of the library file got by get_platform_lib_name
    """
    for root, dirs, files in os.walk(build_dir):
        for f in files:
            original_file_path = os.path.join(root, f)
            try:
                if str(original_file_path) == str(abs_lib_path):
                    pass
                elif f.startswith(file_name) and f.endswith(".pyd"):
                    os.rename(original_file_path, abs_lib_path)
                elif not f.endswith(ext_name):
                    os.remove(original_file_path)
            except OSError as e:
                logger.warning(f"Handling file error: {e}")


def get_file_size_and_sha256(file_path: str) -> tuple[str, int]:
    """
    Compute the SHA256 hash and file size for a specified file.

    :param file_path: The path to the file.
    :return: A tuple containing the base64-url-safe-encoded SHA256 hash and
        the file size in bytes.
    """
    size = os.path.getsize(file_path)  # pragma: no cover
    with open(file_path, "rb") as f:  # pragma: no cover
        digest = hashlib.sha256(f.read()).digest()
    sha256_b64url = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("utf-8")
    return sha256_b64url, size


def modify_record(library_dir: str) -> None:
    """
    Add library files to the RECORD file if they are not already present.

    :param library_dir: The directory where library files are stored.
    This ensures that all relevant library files are properly tracked.
    """

    candidates: list[str] = []
    for sitedir in site.getsitepackages():
        candidates.extend(glob.glob(os.path.join(sitedir, "amd_quark*.dist-info")))
    if not candidates:
        # Editable/dev install: no wheel-tracked RECORD to update.
        logger.debug("No amd_quark*.dist-info found; skipping RECORD update.")
        return
    dist_info_dir = candidates[0]

    record_path = os.path.join(dist_info_dir, "RECORD")

    with open(record_path, "r+") as record_file:
        record_content = record_file.read()
        library_files = [
            "libcustom_ops.so",
            "libcustom_ops_gpu.so",
            "custom_ops.dll",
            "custom_ops_gpu.dll",
            "libcustom_ops_torch_legacy.so",
            "libcustom_ops_torch_legacy_gpu.so",
            "custom_ops_torch_legacy.dll",
            "custom_ops_torch_legacy_gpu.dll",
        ]

        for library_file in library_files:
            library_path = os.path.join(library_dir, library_file)
            if os.path.exists(library_path) and library_path not in record_content:
                file_sha256, file_size = get_file_size_and_sha256(library_path)
                record_file.write(f"{library_path},sha256={file_sha256},{file_size}\n")


def _load_or_compile(
    device: str,
    lib: str,
    cpu_compile_fn: Callable[..., None],
    gpu_compile_fn: Callable[..., None],
    extra_cuda_cflags: list[str],
    extra_cflags: list[str],
) -> None:
    """JIT-compile a custom ops library if missing, else load it from disk."""
    abs_lib_path = get_library_path(device, lib=lib)

    if os.path.exists(abs_lib_path):
        logger.info(f"The {device} version of {lib} library already exists at {abs_lib_path}.")
        logger.debug(f"Please reinstall Quark if the source code of {device} version {lib} library has updated.")
        try:
            torch.ops.load_library(abs_lib_path)
        except Exception as e:
            logger.warning(f"Failed to load existing {device} {lib} library: {e}")
        return None

    build_directory, lib_name = os.path.split(abs_lib_path)
    if not os.path.exists(build_directory):
        os.makedirs(build_directory)

    file_name, ext_name = os.path.splitext(lib_name)
    if device.lower() == "cpu":
        cpu_compile_fn(file_name, build_directory, extra_cuda_cflags, extra_cflags)
    else:
        gpu_compile_fn(file_name, build_directory, extra_cuda_cflags, extra_cflags)

    handle_generated_files(build_directory, abs_lib_path, file_name, ext_name)

    modify_record(build_directory)


def load_or_compile_library_core(device: str, extra_cuda_cflags: list[str], extra_cflags: list[str]) -> None:
    """Backward-compatible shim: drives the ORT lib build."""
    _load_or_compile(
        device,
        ORT_LIBRARY_NAME,
        compile_custom_op_cpu_legacy,
        compile_custom_op_gpu_legacy,
        extra_cuda_cflags,
        extra_cflags,
    )


# Backward-compatible alias.
compile_library_core = load_or_compile_library_core


def _compile_custom_ops_stable_abi() -> None:
    """JIT-compile the stable-ABI custom ops; registers ``torch.ops.quark_custom_ops.*`` on dlopen. Requires torch >= 2.10."""
    is_cuda = torch.cuda.is_available()
    is_windows = platform.system().lower() == "windows"

    src = path / "src"
    inc = path / "include"

    # CPU kernels are always linked: ``torch_ops.cc`` dispatches on runtime
    # tensor device, so a CUDA build still routes CPU inputs to CPU kernels.
    sources = [
        str(src / "torch_ops.cc"),
        str(src / "bfp" / "cpu" / "bfp_kernel.cc"),
        str(src / "mx" / "cpu" / "mx_kernel.cc"),
    ]
    if is_cuda:
        sources.extend(
            [
                str(src / "bfp" / "cuda" / "bfp_kernel.cu"),
                str(src / "mx" / "cuda" / "mx_kernel.cu"),
            ]
        )

    define_flags = [
        "-DTORCH_TARGET_VERSION=0x020a000000000000",
        "-DUSE_CUDA" if is_cuda else "-DNO_GPU",
    ]
    if is_windows:
        define_flags.append("-DORT_DLL_IMPORT")
        extra_cflags = ["/O2", "/std:c++17", *define_flags]
    else:
        extra_cflags = ["-O3", "-fdiagnostics-color=always", "-std=c++17", *define_flags]
    extra_cuda_cflags = ["-O3", *define_flags, "-DUSE_CUDA"]

    include_paths = [
        str(inc),
        str(src),
    ]

    logger.info("Compiling stable ABI custom ops via JIT. First-time compilation may take a few minutes...")
    try:
        load(
            name="quark_custom_ops_stable_abi",
            sources=sources,
            extra_cflags=extra_cflags,
            extra_cuda_cflags=extra_cuda_cflags,
            extra_include_paths=include_paths,
            is_python_module=False,
            verbose=False,
        )
        logger.info("Stable ABI custom ops JIT compilation complete.")
    except Exception as e:
        logger.warning(f"Stable ABI custom ops JIT compilation failed: {str(e)}")


def _ort_lib_cflags() -> tuple[list[str], list[str]]:
    """Cflags for the ORT lib JIT; adds ``-DTORCH_OP`` on torch < 2.10 so the artifact also carries the pybind11 surface."""
    extra_cflags: list[str] = []
    include_path_prefix = "-I" + str(path)
    ort_include = "/include/onnxruntime-1.17.0/onnxruntime"
    extra_cflags.append(include_path_prefix + "/include")
    extra_cflags.append(include_path_prefix + "/src")
    extra_cflags.append(include_path_prefix + ort_include)
    extra_cflags.append(include_path_prefix + ort_include + "/core/session")
    extra_cflags.append(include_path_prefix + "/include/gsl-4.0.0")
    if not _torch_supports_stable_abi():
        extra_cflags.append("-DTORCH_OP")
    if platform.system().lower() == "windows":
        extra_cflags.append("-DORT_DLL_IMPORT")

    extra_cuda_cflags: list[str] = []
    extra_cuda_cflags.append(include_path_prefix + ort_include)
    extra_cuda_cflags.append(include_path_prefix + ort_include + "/core/session")
    extra_cuda_cflags.append(include_path_prefix + "/include/gsl-4.0.0")
    return extra_cuda_cflags, extra_cflags


def _set_torch_cuda_arch_list() -> None:
    capability = torch.cuda.get_device_capability(0)
    arch_list = f"{capability[0]}.{capability[1]}" if capability else None
    if arch_list and len(arch_list) > 0:
        os.environ["TORCH_CUDA_ARCH_LIST"] = arch_list


def _compile_ort_library() -> None:
    """JIT-compile ``libcustom_ops{,_gpu}``; ORT-only on torch >= 2.10, ORT + pybind11 on older torch."""
    extra_cuda_cflags, extra_cflags = _ort_lib_cflags()

    _load_or_compile(
        "CPU",
        ORT_LIBRARY_NAME,
        compile_custom_op_cpu_legacy,
        compile_custom_op_gpu_legacy,
        extra_cuda_cflags,
        extra_cflags,
    )

    if torch.cuda.is_available():
        _set_torch_cuda_arch_list()
        _load_or_compile(
            "GPU",
            ORT_LIBRARY_NAME,
            compile_custom_op_cpu_legacy,
            compile_custom_op_gpu_legacy,
            extra_cuda_cflags,
            extra_cflags,
        )


def _compile_torch_legacy_library() -> None:
    """JIT-compile the test-only ``libcustom_ops_torch_legacy{,_gpu}``; only invoked on torch >= 2.10."""
    # ``-DTORCH_LEGACY_LIB`` selects the matching ``LIBRARY_FILE_NAME`` arm in
    # ``src/legacy/torch_ops.cc`` so the pybind11 module name matches the .so.
    extra_cflags = [
        "-I" + str(path / "include"),
        "-I" + str(path / "src"),
        "-DTORCH_OP",
        "-DTORCH_LEGACY_LIB",
    ]
    extra_cuda_cflags: list[str] = ["-DTORCH_LEGACY_LIB"]

    _load_or_compile(
        "CPU",
        TORCH_LEGACY_LIBRARY_NAME,
        compile_custom_op_cpu_torch_legacy,
        compile_custom_op_gpu_torch_legacy,
        extra_cuda_cflags,
        extra_cflags,
    )

    if torch.cuda.is_available():
        _set_torch_cuda_arch_list()
        _load_or_compile(
            "GPU",
            TORCH_LEGACY_LIBRARY_NAME,
            compile_custom_op_cpu_torch_legacy,
            compile_custom_op_gpu_torch_legacy,
            extra_cuda_cflags,
            extra_cflags,
        )


# Backward-compatible alias for the pre-split symbol name.
_compile_legacy_library = _compile_ort_library


def compile_library() -> None:
    """JIT-compile the custom-ops libraries; on torch >= 2.10 the test-only pybind11 lib is deferred to the test conftest."""
    start_time = time.time()

    logging.basicConfig(level=logging.INFO, force=True)
    logger.info("Checking custom ops library ...")

    if _torch_supports_stable_abi():
        _compile_custom_ops_stable_abi()
        _compile_ort_library()
        logger.info("PyTorch %s: deferring torch-legacy build to first test consumer.", torch.__version__)
    else:
        _compile_ort_library()
        logger.info("PyTorch %s: skipping stable-ABI pass (requires >= 2.10).", torch.__version__)

    end_time = time.time()
    execution_time = end_time - start_time
    logger.debug(f"Total time for loading/compilation: {execution_time:.4f} seconds.")


compile_library()
