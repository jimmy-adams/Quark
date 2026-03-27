#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Tests for export flow support of pre-quantized models."""

from __future__ import annotations

from unittest.mock import patch

import torch
import torch.nn as nn

from quark.torch.export.config.config import JsonExporterConfig
from quark.torch.export.main_export.model_post_process import ModelPostProcessor, _resolve_model_default_dtype


class FakeCompressedLinear(nn.Module):  # type: ignore[misc]
    def __init__(self) -> None:
        super().__init__()
        self.in_features = 64
        self.out_features = 32
        self.weight = nn.Parameter(torch.randn(32, 64).to(torch.float8_e4m3fn))
        self.bias = None
        self.weight_scale = torch.ones(32, 1)
        self.weight_zero_point = None
        self.weight_shape = None
        self.weight_g_idx = None


class FakeModelConfig:
    def __init__(self, dtype: object | None = None, torch_dtype: object | None = None) -> None:
        self.dtype = dtype
        self.torch_dtype = torch_dtype


class ModelWithPrequant(nn.Module):  # type: ignore[misc]
    def __init__(
        self,
        model_dtype: torch.dtype | None = None,
        config_dtype: object | None = None,
        config_torch_dtype: object | None = None,
    ) -> None:
        super().__init__()
        self.prequant = FakeCompressedLinear()
        self._model_dtype = model_dtype
        self.config = FakeModelConfig(dtype=config_dtype, torch_dtype=config_torch_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x

    @property
    def dtype(self) -> torch.dtype | None:
        return self._model_dtype


def test_prequant_linear_converted_to_nn_linear() -> None:
    """ModelPostProcessor prioritizes model.dtype for pre-quantized export fallback."""
    model = ModelWithPrequant(
        model_dtype=torch.bfloat16,
        config_dtype="float32",
        config_torch_dtype=torch.float32,
    )
    config = JsonExporterConfig(weight_format="fake_quantized")
    received_dtype: torch.dtype | None = None

    def fake_dequantize(module: nn.Module, dtype: torch.dtype | None = None) -> nn.Linear:
        nonlocal received_dtype
        received_dtype = dtype
        w = module.weight.detach().float() * module.weight_scale.float()
        if dtype is not None:
            w = w.to(dtype)
        lin = nn.Linear(module.in_features, module.out_features, bias=False, dtype=w.dtype)
        lin.weight = nn.Parameter(w, requires_grad=False)
        lin.bias = None
        return lin

    with (
        patch(
            "quark.torch.quantization.inverse_quantizer.is_prequantized_linear",
            side_effect=lambda m: isinstance(m, FakeCompressedLinear),
        ),
        patch(
            "quark.torch.export.main_export.model_post_process.dequantize_prequantized_to_linear",
            side_effect=fake_dequantize,
        ),
    ):
        processed = ModelPostProcessor(model, config, custom_mode="default", output_quant=False).get_processed_model()

    assert isinstance(processed.prequant, nn.Linear)
    assert received_dtype == torch.bfloat16
    assert processed.prequant.weight.dtype == torch.bfloat16
    assert processed.prequant.weight.shape == (32, 64)


def test_resolve_model_default_dtype_from_string() -> None:
    """String dtype values should be resolved with case-insensitive matching."""
    model = ModelWithPrequant(
        model_dtype=None,
        config_dtype=None,
        config_torch_dtype="BFLOAT16",
    )

    assert _resolve_model_default_dtype(model) == torch.bfloat16


def test_resolve_model_default_dtype_from_unknown_string() -> None:
    """Unknown string dtype values should not be resolved."""
    model = ModelWithPrequant(
        model_dtype=None,
        config_dtype=None,
        config_torch_dtype="UNKNOWN_DTYPE",
    )

    assert _resolve_model_default_dtype(model) is None


def test_resolve_model_default_dtype_ignores_unsupported_torch_dtype() -> None:
    """Unsupported torch.dtype values should be ignored in favor of supported sources."""
    model = ModelWithPrequant(
        model_dtype=torch.float64,
        config_dtype="float16",
        config_torch_dtype=None,
    )

    assert _resolve_model_default_dtype(model) == torch.float16
