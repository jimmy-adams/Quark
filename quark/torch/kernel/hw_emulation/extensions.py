#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""JIT loader / fallback compiler for the torch ``hw_emulation`` extension.

JIT/AOT call-site contract: source lists and include paths are sourced
exclusively from :mod:`quark.common.torch_cpp_build_specs.torch_ops` via the
per-artifact ``*_sources(*, use_cuda)`` and ``*_include_paths()`` helpers.
Inline ``Path(...) / "csrc/..."`` literals and ad-hoc compositions of section
helpers are not allowed here; see
:mod:`quark.common.torch_cpp_build_specs` for the full policy.
"""

import os
import platform
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.cpp_extension import _get_build_directory, load

from quark.common.torch_cpp_build_specs import TORCH_TARGET_VERSION_DEFINE
from quark.common.torch_cpp_build_specs.torch_ops import (
    legacy_hw_emulation_sources,
    torch_include_paths,
    torch_ops_sources,
)
from quark.common.torch_cpp_ext import compose_compile_flags, set_rocm_user_architecture
from quark.common.utils.log import ScreenLogger
from quark.common.utils.torch_utils import torch_supports_stable_abi

logger = ScreenLogger(__name__)
path = Path(__file__).parent


def compile_kernel_legacy(
    kernel_name: str, compile_dir: str | None, extra_cuda_cflags: list[str], extra_cflags: list[str]
) -> Any:  # pragma: no cover
    r"""JIT-build the legacy pybind11 hw_emulation module; returns the loaded
    module, or ``None`` on compile failure.
    """
    try:
        verbose_flag = False
        compile_dir = "" if compile_dir is None else compile_dir
        compile_dir = (
            _get_build_directory(kernel_name, verbose_flag) if compile_dir is None or compile_dir == "" else compile_dir
        )

        if not os.path.exists(compile_dir):
            os.makedirs(compile_dir)

        is_cuda = torch.cuda.is_available()
        sources = legacy_hw_emulation_sources(use_cuda=is_cuda)

        if is_cuda:
            extra_cflags.append("-DUSE_CUDA")
            extra_cuda_cflags.append("-DUSE_CUDA")

        with set_rocm_user_architecture():
            build_arch = ""
            if torch.version.hip is not None:
                if os.environ.get("PYTORCH_ROCM_ARCH", None) is not None:
                    build_arch = f" Building for architectures PYTORCH_ROCM_ARCH='{os.environ['PYTORCH_ROCM_ARCH']}'."
            elif torch.version.cuda is not None:
                if os.environ.get("TORCH_CUDA_ARCH_LIST", None) is not None:
                    build_arch = (
                        f" Building for architectures TORCH_CUDA_ARCH_LIST='{os.environ['TORCH_CUDA_ARCH_LIST']}'."
                    )

            logger.info(
                f"Legacy JIT build directory: {compile_dir}. First-time compilation may take a few minutes...{build_arch}"
            )

            return load(
                name=kernel_name,
                sources=sources,
                build_directory=compile_dir,
                extra_cuda_cflags=extra_cuda_cflags,
                extra_cflags=extra_cflags,
                extra_include_paths=torch_include_paths(),
                verbose=verbose_flag,
            )
    except Exception as e:
        logger.exception("C++ kernel compile error (legacy JIT)\n" + str(e))
    return None


compile_kernel = compile_kernel_legacy  # back-compat alias


def _jit_compile_stable_abi() -> Any:
    """JIT-build the stable-ABI hw_emulation sources; returns the
    ``torch.ops.quark_hw_emulation`` packet, or ``None`` on torch < 2.10 or
    compile failure.
    """
    if not torch_supports_stable_abi():
        logger.info(
            f"PyTorch {torch.__version__} is too old for stable-ABI JIT compilation "
            f"(requires >= 2.10); skipping stable-ABI JIT."
        )
        return None

    is_cuda = torch.cuda.is_available()
    is_windows = platform.system().lower() == "windows"

    try:
        sources = torch_ops_sources(use_cuda=is_cuda)
        extra_cflags, extra_cuda_cflags = compose_compile_flags(
            use_cuda=is_cuda,
            is_windows=is_windows,
            debug=False,
            extra_defines=[TORCH_TARGET_VERSION_DEFINE],
        )

        with set_rocm_user_architecture():
            logger.info(
                "Compiling stable ABI hw_emulation extension via JIT. First-time compilation may take a few minutes..."
            )
            load(
                name="quark_hw_emulation_stable_abi",
                sources=sources,
                extra_cflags=extra_cflags,
                extra_cuda_cflags=extra_cuda_cflags,
                extra_include_paths=torch_include_paths(),
                is_python_module=False,
                verbose=False,
            )
    except Exception as e:
        logger.warning(f"Stable ABI JIT compilation failed: {e}")
        return None

    logger.info("Stable ABI JIT compilation complete.")
    return torch.ops.quark_hw_emulation


def _compile_torch_legacy_library() -> Any:
    """Build compiler flags and invoke the legacy JIT kernel compilation."""
    is_cuda_runtime = torch.version.cuda
    is_gpu_mode = torch.cuda.is_available()
    extra_cuda_cflags = ["-DIS_CUDA_RUNTIME=" + str(is_cuda_runtime)]
    extra_cflags = ["-DIS_CUDA_RUNTIME=" + str(is_cuda_runtime)]
    if is_gpu_mode:
        if is_cuda_runtime:
            extra_cuda_cflags.extend(["-O2", "--extended-lambda"])
        else:
            extra_cuda_cflags.extend(["-O2"])
    return compile_kernel_legacy("kernel_ext", None, extra_cuda_cflags, extra_cflags)


def _initialize_kernels() -> tuple[Any, Any]:
    """Returns ``(legacy_kernel_ext, stable_abi_kernel_ext)``. On torch >= 2.10
    only stable-ABI is built at import; legacy is opt-in via
    ``_compile_torch_legacy_library`` (used by dual-variant tests). On older
    torch only legacy is built and a build failure is fatal.
    """
    if torch_supports_stable_abi():
        return None, _jit_compile_stable_abi()

    # Branch only reachable in tests that patch torch_supports_stable_abi.
    legacy = _compile_torch_legacy_library()
    if legacy is None:
        raise RuntimeError(
            "Legacy hw_emulation kernel build failed and stable-ABI is unavailable on this PyTorch version"
        )
    return legacy, None


logger.info("C++ kernel loading check start.")
start_time = time.time()

legacy_kernel_ext: Any
stable_abi_kernel_ext: Any
legacy_kernel_ext, stable_abi_kernel_ext = _initialize_kernels()

kernel_ext: Any = stable_abi_kernel_ext if stable_abi_kernel_ext is not None else legacy_kernel_ext

end_time = time.time()
execution_time = end_time - start_time
logger.info(f"C++ kernel loading/compilation is complete. Total time: {execution_time:.4f} seconds")
