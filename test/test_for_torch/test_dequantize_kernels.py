#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Tests for dequantize_fp8_per_block and dequantize_int_per_group_affine kernels."""

from __future__ import annotations

import torch

from quark.torch.kernel.hw_emulation.hw_emulation_interface import (
    dequantize_fp8_per_block_impl,
    dequantize_int_per_group_affine,
)


# =============================================================================
# dequantize_fp8_per_block
# =============================================================================
def test_fp8_per_block_basic_and_different_scales() -> None:
    """Per-block dequantize: correct shape/dtype, uniform scale, and per-block scale."""
    M, N, BM, BN = 4, 8, 4, 4
    inputs = torch.ones(M, N).to(torch.float8_e4m3fn)
    scale = torch.tensor([[1.0, 3.0]])  # 1 row-block, 2 col-blocks

    result = dequantize_fp8_per_block_impl(inputs, scale, (BM, BN))
    assert result.shape == (M, N) and result.dtype == torch.float32
    assert torch.allclose(result[:, :4], torch.ones(M, 4))
    assert torch.allclose(result[:, 4:], torch.full((M, 4), 3.0))


def test_fp8_per_block_non_divisible_fallback() -> None:
    """Non-divisible dimensions use the padding fallback path."""
    M, N, BM, BN = 10, 8, 4, 4
    inputs = torch.ones(M, N).to(torch.float8_e4m3fn)
    scale = torch.full((3, 2), 2.0)  # ceil(10/4)=3

    result = dequantize_fp8_per_block_impl(inputs, scale, (BM, BN))
    assert result.shape == (M, N)
    assert torch.allclose(result, torch.full((M, N), 2.0))


# =============================================================================
# dequantize_int_per_group_affine
# =============================================================================
def test_int_per_group_scale_and_zero_point() -> None:
    """Per-group dequantize: scale and zero_point applied correctly per group."""
    inputs = torch.full((1, 8), 10, dtype=torch.int8)
    scale = torch.tensor([[2.0, 3.0]])
    zp = torch.tensor([[3.0, 5.0]])

    result = dequantize_int_per_group_affine(inputs, scale, zp, axis=1, group_size=4)
    assert result.shape == (1, 8)
    # (10 - 3) * 2 = 14 for group 0, (10 - 5) * 3 = 15 for group 1
    assert torch.allclose(result[0, :4], torch.full((4,), 14.0))
    assert torch.allclose(result[0, 4:], torch.full((4,), 15.0))


def test_int_per_group_identity() -> None:
    """Scale=1, zero_point=0 should return the input as float."""
    inputs = torch.randint(-128, 127, (4, 16), dtype=torch.int8)
    scale = torch.ones(4, 2)
    zp = torch.zeros(4, 2)

    result = dequantize_int_per_group_affine(inputs, scale, zp, axis=1, group_size=8)
    assert result.shape == (4, 16)
    assert torch.allclose(result, inputs.float())
