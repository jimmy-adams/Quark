#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""JIT loader / fallback compiler for the ONNX custom-ops extensions.

JIT/AOT call-site contract: source lists and include paths are sourced
exclusively from :mod:`quark.common.torch_cpp_build_specs.onnx_ops` via the
per-artifact ``*_sources(*, use_cuda)`` and ``*_include_paths()`` helpers
(``ort_lib_jit_sources``, ``torch_legacy_jit_sources``,
``onnx_ops_jit_stable_abi_sources``, ``stable_abi_include_paths``,
``ort_include_paths``). Section helpers (``ort_glue_sources``,
``shared_kernel_sources_*``, …) are not part of the call-site contract and
must not be composed inline here; see
:mod:`quark.common.torch_cpp_build_specs` for the full policy.
"""

import base64
import glob
import hashlib
import logging
import os
import platform
import site
import time
from collections.abc import Callable
from typing import Any

import torch
from torch.utils.cpp_extension import _get_build_directory, load

from quark.common.torch_cpp_build_specs import (
    ONNX_OPS_JIT_STABLE_ABI_NAME,
    ORT_WINDOWS_DEFINE,
    TORCH_TARGET_VERSION_DEFINE,
)
from quark.common.torch_cpp_build_specs.onnx_ops import (
    onnx_ops_jit_stable_abi_sources,
    ort_include_paths,
    ort_lib_jit_sources,
    stable_abi_include_paths,
    torch_legacy_jit_sources,
)
from quark.common.torch_cpp_ext import compose_compile_flags
from quark.common.utils.log import ScreenLogger, log_errors
from quark.common.utils.torch_utils import torch_supports_stable_abi

logger = ScreenLogger(__name__)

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
    extra_cflags.append("-DNO_GPU")  # higher priority than USE_ROCM
    try:
        sources_list = ort_lib_jit_sources(use_cuda=False, include_legacy_torch_ops="-DTORCH_OP" in extra_cflags)
        logger.info("Start compiling CPU version of custom ops library (JIT fallback).")
        load(
            name=name,
            sources=sources_list,
            build_directory=build_directory,
            extra_cuda_cflags=extra_cuda_cflags,
            extra_cflags=extra_cflags,
            extra_include_paths=stable_abi_include_paths(),
            verbose=False,
        )
        logger.info("CPU version of custom ops library compiled successfully (JIT fallback).")
    except Exception as e:
        if isinstance(e, ImportError):
            logger.info("CPU version of custom ops library compiled successfully (JIT fallback).")
        else:
            logger.warning(f"CPU version of custom ops library compilation failed: {str(e)}")
    extra_cflags.remove("-DNO_GPU")


def compile_custom_op_gpu_legacy(
    name: str, build_directory: str | None, extra_cuda_cflags: list[str], extra_cflags: list[str]
) -> None:
    """JIT-compile the GPU ORT custom-ops library; includes pybind11 torch surface iff ``-DTORCH_OP``."""
    # cpp_extension auto-defines USE_ROCM on HIP; legacy kernels gate on
    # USE_CUDA vs USE_ROCM separately, so we do NOT add -DUSE_CUDA on ROCm.
    if torch.version.hip:
        pass
    else:
        extra_cflags.append("-DUSE_CUDA")
        extra_cuda_cflags.append("-DUSE_CUDA")
    try:
        sources_list = ort_lib_jit_sources(use_cuda=True, include_legacy_torch_ops="-DTORCH_OP" in extra_cflags)
        logger.info("Start compiling GPU version of custom ops library (JIT fallback).")
        load(
            name=name,
            sources=sources_list,
            build_directory=build_directory,
            extra_cuda_cflags=extra_cuda_cflags,
            extra_cflags=extra_cflags,
            extra_include_paths=stable_abi_include_paths(),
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
        sources_list = torch_legacy_jit_sources(use_cuda=False)
        logger.info("Start compiling CPU version of torch-legacy custom ops library (JIT fallback).")
        load(
            name=name,
            sources=sources_list,
            build_directory=build_directory,
            extra_cuda_cflags=extra_cuda_cflags,
            extra_cflags=extra_cflags,
            extra_include_paths=stable_abi_include_paths(),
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
        sources_list = torch_legacy_jit_sources(use_cuda=True)
        logger.info("Start compiling GPU version of torch-legacy custom ops library (JIT fallback).")
        load(
            name=name,
            sources=sources_list,
            build_directory=build_directory,
            extra_cuda_cflags=extra_cuda_cflags,
            extra_cflags=extra_cflags,
            extra_include_paths=stable_abi_include_paths(),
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

    sources = onnx_ops_jit_stable_abi_sources(use_cuda=is_cuda)
    extra_cflags, extra_cuda_cflags = compose_compile_flags(
        use_cuda=is_cuda,
        is_windows=is_windows,
        debug=False,
        extra_defines=[TORCH_TARGET_VERSION_DEFINE],
        extra_windows_defines=[ORT_WINDOWS_DEFINE],
    )

    logger.info("Compiling stable ABI custom ops via JIT. First-time compilation may take a few minutes...")
    try:
        load(
            name=ONNX_OPS_JIT_STABLE_ABI_NAME,
            sources=sources,
            extra_cflags=extra_cflags,
            extra_cuda_cflags=extra_cuda_cflags,
            extra_include_paths=stable_abi_include_paths(),
            is_python_module=False,
            verbose=False,
        )
        logger.info("Stable ABI custom ops JIT compilation complete.")
    except Exception as e:
        logger.warning(f"Stable ABI custom ops JIT compilation failed: {str(e)}")


def _ort_lib_cflags() -> tuple[list[str], list[str]]:
    """Cflags for the legacy ORT lib JIT: ORT include ``-I`` flags + defines.

    ORT headers go through ``extra_cflags`` (not ``extra_include_paths``) on
    purpose: torch.cpp_extension's HIP path hipifies every header it finds in
    ``extra_include_paths``, which generates ``_hip.h`` siblings of ORT headers
    and breaks builds where the same TU pulls in both the original and the
    hipified copy. Routing via ``-I`` bypasses the hipify scan while keeping
    the headers on the compiler's search path.
    """
    ort_cflags = [f"-I{p}" for p in ort_include_paths()]
    extra_cflags: list[str] = [*ort_cflags]
    if not torch_supports_stable_abi():
        extra_cflags.append("-DTORCH_OP")
    if platform.system().lower() == "windows":
        extra_cflags.append(ORT_WINDOWS_DEFINE)

    # Same ``-I`` set on the nvcc/hipcc command line so ``.cu``/``.hip`` TUs in
    # the legacy GPU build can find ORT headers without resurrecting the
    # hipify-scanned path above.
    extra_cuda_cflags: list[str] = [*ort_cflags]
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
    extra_cflags = ["-DTORCH_OP", "-DTORCH_LEGACY_LIB"]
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

    if torch_supports_stable_abi():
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
