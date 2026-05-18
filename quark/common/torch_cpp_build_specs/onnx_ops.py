#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Section helpers + per-artifact source builders for the ONNX custom-ops extensions.

The wheel ships one ``_C`` artifact (ORT glue + torch_ops + kernels + Windows
PyInit stub); ``build_custom_ops.py`` splits this into separate ``.so``\\s on
the JIT side but reuses the same section helpers below.

JIT/AOT call sites consume the per-artifact builders below, never the
section helpers directly (see :mod:`quark.common.torch_cpp_build_specs`).
"""

from __future__ import annotations

from pathlib import Path

_QUARK_ROOT = Path(__file__).resolve().parent.parent.parent
_BASE = _QUARK_ROOT / "onnx" / "operators" / "custom_ops"
_SRC = _BASE / "src"
_INC = _BASE / "include"
# pyinit_stub is shared across stable-ABI extensions; lives under common/csrc.
_PYINIT_STUB = _QUARK_ROOT / "common" / "csrc" / "pyinit_stub.cpp"


# --- Section helpers (composed by the per-artifact builders below). ---


def ort_glue_sources() -> list[str]:
    """ORT custom-op registration glue."""
    return [
        str(_SRC / "custom_op_library.cc"),
        str(_SRC / "custom_op_qdq.cc"),
        str(_SRC / "custom_op_in.cc"),
        str(_SRC / "custom_op_bfp.cc"),
        str(_SRC / "custom_op_mx.cc"),
        str(_SRC / "custom_op_lstm.cc"),
    ]


def shared_kernel_sources_cpu() -> list[str]:
    """BFP/MX CPU kernels (shared between ORT and stable-ABI torch surfaces)."""
    return [
        str(_SRC / "bfp" / "cpu" / "bfp_kernel.cc"),
        str(_SRC / "mx" / "cpu" / "mx_kernel.cc"),
    ]


def shared_kernel_sources_cuda() -> list[str]:
    """BFP/MX GPU kernels (``.cu``; torch hipifies on ROCm)."""
    return [
        str(_SRC / "bfp" / "cuda" / "bfp_kernel.cu"),
        str(_SRC / "mx" / "cuda" / "mx_kernel.cu"),
    ]


def ort_bfp_mx_wrappers_cpu() -> list[str]:
    """ORT-side CPU BFP/MX wrappers; same symbols as the CUDA set, so link only one."""
    return [
        str(_SRC / "bfp" / "cpu" / "bfp.cc"),
        str(_SRC / "mx" / "cpu" / "mx.cc"),
    ]


def ort_bfp_mx_wrappers_cuda() -> list[str]:
    """ORT-side CUDA BFP/MX wrappers + qdq quantize_linear."""
    return [
        str(_SRC / "qdq" / "cuda" / "quantize_linear.cu"),
        str(_SRC / "bfp" / "cuda" / "bfp.cc"),
        str(_SRC / "mx" / "cuda" / "mx.cc"),
    ]


def torch_ops_source() -> list[str]:
    """Stable-ABI ``torch_ops.cc``."""
    return [str(_SRC / "torch_ops.cc")]


def legacy_torch_ops_source() -> list[str]:
    """Pre-stable-ABI pybind11 ``legacy/torch_ops.cc``."""
    return [str(_SRC / "legacy" / "torch_ops.cc")]


def pyinit_stub_source() -> str:
    """Path to the stable-ABI ``pyinit_stub.cpp`` shim (Windows setuptools)."""
    return str(_PYINIT_STUB)


def stable_abi_include_paths() -> list[str]:
    """Include dirs for ONNX custom-op sources (``include/`` + ``src/``)."""
    return [str(_INC), str(_SRC)]


def ort_include_paths() -> list[str]:
    """ORT headers + GSL."""
    return [
        str(_INC / "onnxruntime-1.17.0" / "onnxruntime"),
        str(_INC / "onnxruntime-1.17.0" / "onnxruntime" / "core" / "session"),
        str(_INC / "gsl-4.0.0"),
    ]


# --- Per-artifact source builders. ---


def onnx_ops_aot_sources(*, use_cuda: bool) -> list[str]:
    """AOT wheel ``_C`` source list: ORT glue + torch_ops + kernels.

    CPU and CUDA bfp/mx wrappers export the same symbols, so exactly one set
    links per build. Legacy pybind11 ``torch_ops.cc`` is dev-tree-only.
    """
    sources = [
        *ort_glue_sources(),
        *shared_kernel_sources_cpu(),
        *torch_ops_source(),
        pyinit_stub_source(),
    ]
    if use_cuda:
        sources.extend(shared_kernel_sources_cuda())
        sources.extend(ort_bfp_mx_wrappers_cuda())
    else:
        sources.extend(ort_bfp_mx_wrappers_cpu())
    return sources


def onnx_ops_jit_stable_abi_sources(*, use_cuda: bool) -> list[str]:
    """JIT stable-ABI ``torch_ops`` + kernels artifact (no ORT glue).

    CPU kernels stay linked on the CUDA build: ``torch_ops`` dispatches on
    runtime tensor device.
    """
    sources = [
        *torch_ops_source(),
        *shared_kernel_sources_cpu(),
    ]
    if use_cuda:
        sources.extend(shared_kernel_sources_cuda())
    return sources


def ort_lib_jit_sources(*, use_cuda: bool, include_legacy_torch_ops: bool = False) -> list[str]:
    """JIT source list for the legacy ORT lib (``libcustom_ops{,_gpu}``).

    ``include_legacy_torch_ops`` adds the pybind11 surface for torch < 2.10
    (gated on ``-DTORCH_OP``); on torch >= 2.10 the pybind11 surface ships
    in the separate ``custom_ops_torch_legacy`` artifact.

    bfp/mx CPU and CUDA wrappers export the same symbols, so exactly one
    set is linked per build.
    """
    sources = [*ort_glue_sources()]
    if use_cuda:
        sources.extend(ort_bfp_mx_wrappers_cuda())
        sources.extend(shared_kernel_sources_cuda())
    else:
        sources.extend(ort_bfp_mx_wrappers_cpu())
        sources.extend(shared_kernel_sources_cpu())
    if include_legacy_torch_ops:
        sources.extend(legacy_torch_ops_source())
    return sources


def torch_legacy_jit_sources(*, use_cuda: bool) -> list[str]:
    """JIT source list for the test-only ``libcustom_ops_torch_legacy{,_gpu}``.

    Pre-stable-ABI pybind11 + raw kernels only; no ORT glue. Built on-demand
    by the test conftest on torch >= 2.10.
    """
    sources = [*legacy_torch_ops_source()]
    sources.extend(shared_kernel_sources_cuda() if use_cuda else shared_kernel_sources_cpu())
    return sources
