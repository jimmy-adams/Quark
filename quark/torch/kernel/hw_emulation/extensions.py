#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import os
import platform
import time
from pathlib import Path
from types import TracebackType
from typing import Any

import torch
from torch.utils.cpp_extension import _get_build_directory, load

from quark.common.utils.log import ScreenLogger
from quark.common.utils.torch_utils import _torch_supports_stable_abi

logger = ScreenLogger(__name__)
path = Path(__file__).parent


class set_rocm_user_architecture:
    """Fetches set of detected devices for local machine only, to prevent the processing of all HIP architectures."""

    def __enter__(self) -> None:
        """Assigns the detected gpu architectures to PYTORCH_ROCM_ARCH environment variable, to ensure kernel compilation for only the detected HIP architectures."""
        if (torch.version.hip is not None) and (os.getenv("PYTORCH_ROCM_ARCH") is None):
            num_devices = torch.cuda.device_count()
            detected_architectures = set()
            for device in range(num_devices):
                device_properties = torch.cuda.get_device_properties(device)
                if hasattr(device_properties, "gcnArchName"):
                    user_arch = (device_properties.gcnArchName).split(":", 1)[0]
                    detected_architectures.add(user_arch)
            if detected_architectures:
                os.environ["PYTORCH_ROCM_ARCH"] = ";".join(detected_architectures)

    def __exit__(
        self, exc_type: type[BaseException] | None, exc_value: BaseException | None, exc_traceback: TracebackType | None
    ) -> None:
        """Unsets the PYTORCH_ROCM_ARCH environment variable to prevent future complications or issues."""
        if exc_type is None:
            if (torch.version.hip is not None) and (os.getenv("PYTORCH_ROCM_ARCH") is not None):
                os.environ.pop("PYTORCH_ROCM_ARCH", None)
        else:
            logger.error("Exception Occurred of type %s.", exc_value, exc_info=(exc_type, exc_value, exc_traceback))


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

        sources = [
            str(path / "csrc/legacy/python_function_export.cpp"),
            str(path / "csrc/legacy/mx/cpu/funcs.cpp"),
            str(path / "csrc/legacy/tqt/tqt_op.cpp"),
        ]

        if torch.cuda.is_available():
            sources.append(str(path / "csrc/legacy/fake_tensor_cuda_hip.cu"))
            sources.append(str(path / "csrc/mx/cuda/funcs.cu"))
            sources.append(str(path / "csrc/tqt/tqt.cu"))
            sources.append(str(path / "csrc/tqt/cu_utils.cc"))

            sources.append(str(path / "csrc/legacy/mxfp4/dequantize.cu"))
            sources.append(str(path / "csrc/legacy/mxfp4/fake.cu"))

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
                extra_include_paths=[
                    str(path / "csrc"),
                    str(path.parent.parent / "include"),
                ],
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
    if not _torch_supports_stable_abi():
        logger.info(
            f"PyTorch {torch.__version__} is too old for stable-ABI JIT compilation "
            f"(requires >= 2.10); skipping stable-ABI JIT."
        )
        return None

    is_cuda = torch.cuda.is_available()
    is_windows = platform.system().lower() == "windows"

    try:
        sources = [
            str(path / "csrc/python_function_export.cpp"),
            str(path / "csrc/mx/cpu/funcs.cpp"),
            str(path / "csrc/tqt/tqt_op.cpp"),
            str(path / "csrc/stable_ops_bindings.cpp"),
            str(path.parent.parent / "utils" / "pyinit_stub.cpp"),
        ]
        if is_cuda:
            sources.extend(
                [
                    str(path / "csrc/fake_tensor_cuda_hip.cu"),
                    str(path / "csrc/mx/cuda/funcs.cu"),
                    str(path / "csrc/mxfp4/dequantize.cu"),
                    str(path / "csrc/mxfp4/fake.cu"),
                    str(path / "csrc/tqt/tqt.cu"),
                ]
            )

        define_flags = [
            "-DTORCH_TARGET_VERSION=0x020a000000000000",
            "-DUSE_CUDA" if is_cuda else "-DNO_GPU",
        ]
        if is_windows:  # pragma: no cover - Linux-only CI
            extra_cflags = ["/O2", "/std:c++17", *define_flags]
        else:
            extra_cflags = ["-O3", "-fdiagnostics-color=always", "-std=c++17", *define_flags]
        extra_cuda_cflags = ["-O3", *define_flags, "-DUSE_CUDA"]

        include_paths = [
            str(path / "csrc"),
            str(path.parent.parent / "include"),
        ]

        with set_rocm_user_architecture():
            logger.info(
                "Compiling stable ABI hw_emulation extension via JIT. First-time compilation may take a few minutes..."
            )
            load(
                name="quark_hw_emulation_stable_abi",
                sources=sources,
                extra_cflags=extra_cflags,
                extra_cuda_cflags=extra_cuda_cflags,
                extra_include_paths=include_paths,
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
    if _torch_supports_stable_abi():
        return None, _jit_compile_stable_abi()

    # Branch only reachable in tests that patch _torch_supports_stable_abi.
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
