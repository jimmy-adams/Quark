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
from quark.torch.export.main_export.model_post_process import ModelPostProcessor


class FakeCompressedLinear(nn.Module):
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


class ModelWithPrequant(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.prequant = FakeCompressedLinear()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def test_prequant_linear_converted_to_nn_linear() -> None:
    """ModelPostProcessor converts pre-quantized linears to nn.Linear during export."""
    model = ModelWithPrequant()
    config = JsonExporterConfig(weight_format="fake_quantized")

    def fake_dequantize(module: nn.Module, dtype: torch.dtype | None = None) -> nn.Linear:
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
    assert processed.prequant.weight.dtype == torch.float32
    assert processed.prequant.weight.shape == (32, 64)
