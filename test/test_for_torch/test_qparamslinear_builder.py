#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Tests for :mod:`quark.torch.export.nn.modules.qparamslinear_builder`."""

from unittest.mock import Mock, patch

import torch
from torch import nn

from quark.torch.export.nn.modules.qparamslinear import QParamsLinear
from quark.torch.export.nn.modules.qparamslinear_builder import ExportBuilder, ImportBuilder
from quark.torch.quantization.config.config import QLayerConfig, QTensorConfig
from quark.torch.quantization.config.type import Dtype, QSchemeType
from quark.torch.quantization.observer.observer import PerTensorMinMaxObserver

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

FP8_PER_TENSOR_SPEC = QTensorConfig(
    dtype=Dtype.fp8_e4m3, qscheme=QSchemeType.per_tensor, observer_cls=PerTensorMinMaxObserver, is_dynamic=False
)


def test_export_builder_build_quantizers():
    """Cover ExportBuilder.build_quantizers all four branches (weight, bias, input, output)
    and build_bias returning None when source has no bias.
    """
    mock_source = Mock(
        spec=[
            "weight_qspec",
            "weight_quantizer",
            "bias_qspec",
            "bias_quantizer",
            "input_qspec",
            "input_quantizer",
            "output_qspec",
            "output_quantizer",
            "is_prequantized",
            "weight",
            "bias",
        ],
    )
    mock_source.weight_qspec = FP8_PER_TENSOR_SPEC
    mock_source.weight_quantizer = Mock()
    mock_source.bias_qspec = FP8_PER_TENSOR_SPEC
    mock_source.bias_quantizer = Mock()
    mock_source.input_qspec = FP8_PER_TENSOR_SPEC
    mock_source.input_quantizer = Mock()
    mock_source.output_qspec = FP8_PER_TENSOR_SPEC
    mock_source.output_quantizer = Mock()
    mock_source.bias = None

    builder = ExportBuilder(mock_source, reorder=False, custom_mode="fp8")

    target = Mock(spec=QParamsLinear)
    target.weight_quantizer = None
    target.bias_quantizer = None
    target.input_quantizer = None
    target.output_quantizer = None

    mock_real_quantizer = Mock()
    with patch(
        "quark.torch.export.nn.modules.qparamslinear_builder.get_real_quantizer",
        return_value=mock_real_quantizer,
    ) as mock_get_real_quantizer:
        builder.build_quantizers(target, device=torch.device(DEVICE))
        assert mock_get_real_quantizer.call_count == 4
        assert target.weight_quantizer == mock_real_quantizer
        assert target.bias_quantizer == mock_real_quantizer
        assert target.input_quantizer == mock_real_quantizer
        assert target.output_quantizer == mock_real_quantizer

    assert builder.build_bias(device=torch.device(DEVICE)) is None


def test_export_builder_real_quantize_branches():
    """Cover ExportBuilder._real_quantize: float_weight=None path, float_weight
    without weight quantizer path, and bias quantization path.
    """
    # Case 1: float_weight=None with weight_quantizer
    target_case1 = Mock(spec=QParamsLinear)
    target_case1.weight = nn.Parameter(torch.randn(64, 64, device=DEVICE), requires_grad=False)
    target_case1.bias = None
    mock_weight_quantizer = Mock()
    mock_weight_quantizer.is_dynamic = False
    mock_weight_quantizer.to_real_quantize_params = Mock(return_value=torch.randn(64, 64, device=DEVICE))
    mock_weight_quantizer.maybe_convert_and_transpose_scale = Mock()
    mock_weight_quantizer.pack_zero_point = Mock()
    target_case1.weight_quantizer = mock_weight_quantizer
    target_case1.bias_quantizer = None
    target_case1.input_quantizer = None
    target_case1.output_quantizer = None

    ExportBuilder._real_quantize(target_case1, float_weight=None)
    mock_weight_quantizer.to_real_quantize_params.assert_called_once()

    # Case 2: float_weight provided but no weight_quantizer
    target_case2 = Mock(spec=QParamsLinear)
    target_case2.weight = nn.Parameter(torch.randn(64, 64, device=DEVICE), requires_grad=False)
    target_case2.bias = None
    target_case2.weight_quantizer = None
    target_case2.bias_quantizer = None
    target_case2.input_quantizer = None
    target_case2.output_quantizer = None

    float_weight = torch.randn(64, 64, device=DEVICE)
    ExportBuilder._real_quantize(target_case2, float_weight=float_weight)
    assert isinstance(target_case2.weight, nn.Parameter)

    # Case 3: bias quantization
    target_case3 = Mock(spec=QParamsLinear)
    target_case3.weight = nn.Parameter(torch.randn(64, 64, device=DEVICE), requires_grad=False)
    target_case3.bias = nn.Parameter(torch.randn(64, device=DEVICE), requires_grad=False)
    target_case3.weight_quantizer = None
    mock_bias_quantizer = Mock()
    mock_bias_quantizer.is_dynamic = False
    mock_bias_quantizer.to_real_quantize_params = Mock(return_value=torch.randn(64, device=DEVICE))
    mock_bias_quantizer.maybe_convert_and_transpose_scale = Mock()
    mock_bias_quantizer.pack_zero_point = Mock()
    target_case3.bias_quantizer = mock_bias_quantizer
    target_case3.input_quantizer = None
    target_case3.output_quantizer = None

    ExportBuilder._real_quantize(target_case3, float_weight=None)
    mock_bias_quantizer.to_real_quantize_params.assert_called_once()


class FP8Linear(nn.Linear):
    """Simulates transformers.FP8Linear for prequantized path testing."""

    pass


def test_import_builder_prequantized_module():
    """Cover ImportBuilder.resolve_device with weight_packed and
    ImportBuilder.build_bias for prequantized module.
    """
    source = FP8Linear(in_features=64, out_features=64, bias=True)
    source.weight_packed = nn.Parameter(torch.randn(64, 64, device=DEVICE))

    quantization_config = QLayerConfig(weight=FP8_PER_TENSOR_SPEC)
    builder = ImportBuilder(source, reorder=False, custom_mode="fp8", quantization_config=quantization_config)

    resolved_device = builder.resolve_device()
    assert resolved_device.type == torch.device(DEVICE).type

    original_bias = source.bias.detach().clone()
    bias_parameter = builder.build_bias(device=torch.device(DEVICE))
    assert bias_parameter is not None
    assert torch.allclose(bias_parameter.data, original_bias)
    assert not bias_parameter.requires_grad


def test_import_builder_quantizer_config_branches():
    """Cover ImportBuilder.build_quantizers with weight=None, bias config,
    and output config via QParamsLinear.from_module integration.
    """
    # weight=None → falls through to empty weight allocation
    quantization_config_no_weight = QLayerConfig(weight=None, input_tensors=FP8_PER_TENSOR_SPEC)
    float_module = nn.Linear(in_features=64, out_features=64, bias=True, dtype=torch.float32).to(DEVICE)
    qparams_linear_no_weight = QParamsLinear.from_module(
        float_module, custom_mode="fp8", pack_method=None, quant_config=quantization_config_no_weight
    )
    assert qparams_linear_no_weight.weight_quantizer is None
    assert qparams_linear_no_weight.input_quantizer is not None

    # bias config
    quantization_config_with_bias = QLayerConfig(weight=FP8_PER_TENSOR_SPEC, bias=FP8_PER_TENSOR_SPEC)
    float_module_bias = nn.Linear(in_features=64, out_features=64, bias=True, dtype=torch.float32).to(DEVICE)
    qparams_linear_bias = QParamsLinear.from_module(
        float_module_bias, custom_mode="fp8", pack_method=None, quant_config=quantization_config_with_bias
    )
    assert qparams_linear_bias.bias_quantizer is not None

    # output config
    quantization_config_with_output = QLayerConfig(weight=FP8_PER_TENSOR_SPEC, output_tensors=FP8_PER_TENSOR_SPEC)
    float_module_output = nn.Linear(in_features=64, out_features=64, bias=False, dtype=torch.float32).to(DEVICE)
    qparams_linear_output = QParamsLinear.from_module(
        float_module_output, custom_mode="fp8", pack_method=None, quant_config=quantization_config_with_output
    )
    assert qparams_linear_output.output_quantizer is not None

    # _create_and_set_quantizer "weight"
    target = Mock(spec=QParamsLinear)
    target.weight_quantizer = None
    target.bias_quantizer = None
    target.input_quantizer = None
    target.output_quantizer = None
    ImportBuilder._create_and_set_quantizer(
        target,
        "weight",
        FP8_PER_TENSOR_SPEC,
        reorder=False,
        device=torch.device(DEVICE),
        float_dtype=torch.float32,
        real_quantized=True,
    )
    assert target.weight_quantizer is not None
