#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Unit tests for the JIT-compilation helpers in
:mod:`quark.torch.kernel.hw_emulation.extensions`.

These tests exercise the conditional branches that are otherwise only
reachable at *import* time (version gating, load-failure fallback, CUDA
vs ROCm compile-flag selection), so they exist purely to keep the
extension loader self-tested as the variant strategy evolves.
"""

from __future__ import annotations

from unittest import mock

import pytest

from quark.torch.kernel.hw_emulation import extensions


@pytest.mark.parametrize(
    "supports_stable_abi, load_side_effect",
    [
        pytest.param(False, None, id="torch_below_2_10"),
        pytest.param(True, RuntimeError("simulated compile failure"), id="load_raises"),
    ],
)
def test_jit_compile_stable_abi_returns_none_on_failure(supports_stable_abi, load_side_effect):
    """The stable-ABI JIT must short-circuit to ``None`` (without raising)
    both when the running torch lacks stable-ABI support and when the
    underlying ``torch.utils.cpp_extension.load`` call raises, so the
    importer can fall back to the legacy variant instead of crashing."""
    with (
        mock.patch.object(extensions, "_torch_supports_stable_abi", return_value=supports_stable_abi),
        mock.patch.object(extensions, "load", side_effect=load_side_effect) as load_mock,
    ):
        result = extensions._jit_compile_stable_abi()

    assert result is None
    if not supports_stable_abi:
        load_mock.assert_not_called()


def test_compile_torch_legacy_library_cuda_flags():
    """The CUDA runtime branch must append ``-O2`` and ``--extended-lambda``
    to ``extra_cuda_cflags`` (the ROCm branch is exercised at import time
    on ROCm CI)."""
    captured: dict[str, list[str]] = {}

    def _capture(name, _compile_dir, extra_cuda_cflags, extra_cflags):
        captured["extra_cuda_cflags"] = list(extra_cuda_cflags)
        return mock.sentinel.legacy_module

    with (
        mock.patch("torch.version.cuda", "12.8"),
        mock.patch("torch.cuda.is_available", return_value=True),
        mock.patch.object(extensions, "compile_kernel_legacy", side_effect=_capture),
    ):
        result = extensions._compile_torch_legacy_library()

    assert result is mock.sentinel.legacy_module
    assert "-O2" in captured["extra_cuda_cflags"]
    assert "--extended-lambda" in captured["extra_cuda_cflags"]


def test_initialize_kernels_returns_legacy_on_old_torch():
    """When stable-ABI support is unavailable the initializer must build
    the legacy variant and return it in the first slot of the tuple."""
    with (
        mock.patch.object(extensions, "_torch_supports_stable_abi", return_value=False),
        mock.patch.object(extensions, "_compile_torch_legacy_library", return_value=mock.sentinel.legacy) as build_mock,
    ):
        legacy, stable = extensions._initialize_kernels()

    assert legacy is mock.sentinel.legacy
    assert stable is None
    build_mock.assert_called_once()
