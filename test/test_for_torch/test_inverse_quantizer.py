#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""
Tests for quark.torch.quantization.inverse_quantizer module.

Covers:
- CompressedLinearInverseQuantizer  (compressed-tensors FP8 + INT4 models)
- FP8LinearInverseQuantizer         (transformers FP8Linear models)
- Public API functions: create_inverse_quantizer, is_prequantized_linear,
  dequantize_prequantized_to_linear
- Error handling and edge cases
"""

from __future__ import annotations

import gc
from collections.abc import Iterator
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from quark.common.utils.testing_utils import require_torch_cuda
from quark.torch.quantization.inverse_quantizer import (
    CompressedLinearInverseQuantizer,
    FP8LinearInverseQuantizer,
    InverseWeightQuantizer,
    create_inverse_quantizer,
    dequantize_prequantized_to_linear,
    is_prequantized_linear,
)

# ---------------------------------------------------------------------------
# Model IDs
# ---------------------------------------------------------------------------
FP8_LINEAR_MODEL_ID = "Qwen/Qwen3-4B-FP8"
COMPRESSED_FP8_MODEL_ID = "RedHatAI/Llama-3.2-1B-Instruct-FP8-dynamic"
COMPRESSED_INT4_MODEL_ID = "RedHatAI/Qwen2.5-0.5B-quantized.w4a16"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _find_first_module_by_class_name(model: nn.Module, class_name: str) -> nn.Module | None:
    """Walk the module tree and return the first module whose class name matches."""
    for module in model.modules():
        if type(module).__name__ == class_name:
            return module
    return None


def _get_weight(module: nn.Module) -> torch.Tensor:
    """Extract weight (or weight_packed) from a quantized linear module."""
    if hasattr(module, "weight") and module.weight is not None:
        return module.weight
    if hasattr(module, "weight_packed") and module.weight_packed is not None:
        return module.weight_packed
    raise RuntimeError("Cannot find weight in module")


def _assert_valid_dequant(tensor: torch.Tensor, expected_shape: tuple[int, ...]) -> None:
    """Assert tensor has expected shape, float dtype, and all finite values."""
    assert tensor.shape == expected_shape
    assert tensor.dtype in (torch.float16, torch.bfloat16, torch.float32)
    assert torch.isfinite(tensor).all()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def compressed_fp8_model() -> Iterator[nn.Module]:
    """Load the compressed-tensors FP8 model once per module."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        COMPRESSED_FP8_MODEL_ID,
        torch_dtype="auto",
        device_map="cpu",
    )
    yield model
    del model
    gc.collect()


@pytest.fixture(scope="module")
def compressed_int4_model() -> Iterator[nn.Module]:
    """Load the compressed-tensors INT4 model once per module."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        COMPRESSED_INT4_MODEL_ID,
        torch_dtype="auto",
        device_map="cpu",
    )
    yield model
    del model
    gc.collect()


@pytest.fixture(scope="module")
def fp8_linear_model() -> Iterator[nn.Module]:
    """Load the transformers FP8Linear model once per module (requires CUDA)."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        FP8_LINEAR_MODEL_ID,
        torch_dtype="auto",
        device_map="auto",
    )
    yield model
    del model
    gc.collect()
    torch.cuda.empty_cache()


# =============================================================================
# CompressedLinearInverseQuantizer
# =============================================================================
class TestCompressedLinearInverseQuantizer:
    """Tests for CompressedLinearInverseQuantizer (FP8 + INT4)."""

    def test_fp8_dequantize_and_to_linear(self, compressed_fp8_model: nn.Module) -> None:
        """Verify dequantize, dequantize_to_linear, and is_prequantized for FP8 CompressedLinear."""
        module = _find_first_module_by_class_name(compressed_fp8_model, "CompressedLinear")
        assert module is not None
        assert is_prequantized_linear(module) is True

        inv = create_inverse_quantizer(module)
        assert isinstance(inv, CompressedLinearInverseQuantizer)

        expected_shape = (module.out_features, module.in_features)
        _assert_valid_dequant(inv.dequantize(_get_weight(module)), expected_shape)

        linear = dequantize_prequantized_to_linear(module)
        assert isinstance(linear, nn.Linear)
        _assert_valid_dequant(linear.weight, expected_shape)

    def test_int4_dequantize_and_to_linear(self, compressed_int4_model: nn.Module) -> None:
        """Verify dequantize and dequantize_to_linear for INT4 CompressedLinear."""
        module = _find_first_module_by_class_name(compressed_int4_model, "CompressedLinear")
        assert module is not None

        inv = create_inverse_quantizer(module)
        assert isinstance(inv, CompressedLinearInverseQuantizer)

        expected_shape = (module.out_features, module.in_features)
        _assert_valid_dequant(inv.dequantize(_get_weight(module)), expected_shape)

        linear = dequantize_prequantized_to_linear(module)
        assert isinstance(linear, nn.Linear)
        _assert_valid_dequant(linear.weight, expected_shape)


# =============================================================================
# FP8LinearInverseQuantizer
# =============================================================================
class TestFP8LinearInverseQuantizer:
    """Tests for FP8LinearInverseQuantizer (transformers FP8Linear)."""

    @require_torch_cuda
    def test_dequantize_and_to_linear(self, fp8_linear_model: nn.Module) -> None:
        """Verify dequantize, dequantize_to_linear, and is_prequantized for FP8Linear."""
        module = _find_first_module_by_class_name(fp8_linear_model, "FP8Linear")
        assert module is not None
        assert is_prequantized_linear(module) is True

        inv = create_inverse_quantizer(module)
        assert isinstance(inv, FP8LinearInverseQuantizer)
        _assert_valid_dequant(inv.dequantize(module.weight), module.weight.shape)

        linear = dequantize_prequantized_to_linear(module)
        assert isinstance(linear, nn.Linear)
        _assert_valid_dequant(linear.weight, (module.out_features, module.in_features))


class TestDequantizedLinearDType:
    """Tests for dtype alignment when converting to nn.Linear."""

    def test_to_linear_uses_bias_dtype(self) -> None:
        class CompressedLinear(nn.Module):  # type: ignore[misc]
            def __init__(self) -> None:
                super().__init__()
                self.in_features = 8
                self.out_features = 4
                self.weight = nn.Parameter(torch.ones((4, 8), dtype=torch.float32), requires_grad=False)
                self.bias = nn.Parameter(torch.ones(4, dtype=torch.bfloat16), requires_grad=False)

        class FakeInverseQuantizer(InverseWeightQuantizer):
            def dequantize(self, quantized_weight: torch.Tensor) -> torch.Tensor:
                return torch.ones_like(quantized_weight, dtype=torch.float32)

        module = CompressedLinear()
        with patch(
            "quark.torch.quantization.inverse_quantizer.create_inverse_quantizer",
            return_value=FakeInverseQuantizer(),
        ):
            linear = dequantize_prequantized_to_linear(module)

        assert linear.weight.dtype == torch.bfloat16
        assert linear.bias is not None
        assert linear.bias.dtype == torch.bfloat16


# =============================================================================
# Error Handling
# =============================================================================
class TestErrorHandling:
    """Tests for error handling and edge cases."""

    def test_regular_module_rejected(self) -> None:
        """Regular nn.Linear: not prequantized, create/dequantize raise ValueError."""
        linear = nn.Linear(64, 64)
        assert is_prequantized_linear(linear) is False
        with pytest.raises(ValueError, match="Unsupported module type"):
            create_inverse_quantizer(linear)
        with pytest.raises(ValueError, match="is not a pre-quantized linear"):
            dequantize_prequantized_to_linear(linear)

    def test_missing_scale_attributes(self) -> None:
        """Constructors raise when required scale attributes are missing."""

        class FakeNoScale(nn.Module):  # type: ignore[misc]
            def __init__(self) -> None:
                super().__init__()
                self.in_features = self.out_features = 64

                self.weight = nn.Parameter(torch.randn(64, 64))

        with pytest.raises(ValueError, match="weight_scale"):
            CompressedLinearInverseQuantizer(FakeNoScale())
        with pytest.raises(ValueError, match="weight_scale_inv"):
            FP8LinearInverseQuantizer(FakeNoScale())

    def test_base_class_dequantize_not_implemented(self) -> None:
        """InverseWeightQuantizer.dequantize raises NotImplementedError."""
        with pytest.raises(NotImplementedError):
            InverseWeightQuantizer().dequantize(torch.randn(4, 4))
