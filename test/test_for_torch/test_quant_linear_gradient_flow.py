#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Unittest for QuantLinear: verify gradient flows to weight/bias when requires_grad=True.

Run PTQ first via ModelQuantizer so quantizers get calibrated scale/zp, then check that
backward propagates to QuantLinear.weight. This guards against the bug where using
weight.data in tensor_quantize.py breaks gradient flow (grad_norm=0, weights not updating).
"""

import torch
import torch.nn as nn
from torch.export import export_for_training

from quark.common.utils.testing_utils import torch_device
from quark.torch import ModelQuantizer
from quark.torch.quantization.config.config import QConfig, QLayerConfig, QTensorConfig
from quark.torch.quantization.config.type import Dtype, QSchemeType, QuantizationMode, RoundType, ScaleType
from quark.torch.quantization.nn.modules.quantize_linear import QuantLinear
from quark.torch.quantization.observer.observer import PerTensorPowOf2MinMaxObserver

# Same quant config as test_fx_quant_align_hw_pow_of_2.py L67-82
INT8_PER_TENSOR_SPEC = QTensorConfig(
    dtype=Dtype.int8,
    qscheme=QSchemeType.per_tensor,
    observer_cls=PerTensorPowOf2MinMaxObserver,
    symmetric=True,
    scale_type=ScaleType.float,
    round_method=RoundType.half_even,
    is_dynamic=False,
)
quant_tensor_config = QLayerConfig(
    input_tensors=INT8_PER_TENSOR_SPEC,
    output_tensors=INT8_PER_TENSOR_SPEC,
    weight=INT8_PER_TENSOR_SPEC,
    bias=INT8_PER_TENSOR_SPEC,
)
# fx_graph_mode: model is exported to FX GraphModule then quantized
fx_quant_config = QConfig(
    global_quant_config=quant_tensor_config,
    quant_mode=QuantizationMode.fx_graph_mode,
)
# eager_mode: model is passed directly to quantizer, Linear replaced in-place with QuantLinear
eager_quant_config = QConfig(
    global_quant_config=quant_tensor_config,
    quant_mode=QuantizationMode.eager_mode,
)


class TinyLinearModel(nn.Module):
    """Single Linear layer for PTQ + gradient test."""

    def __init__(self, in_features: int = 4, out_features: int = 8):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


# ---------- fx_graph_mode: export to FX then PTQ ----------


def _get_quant_linear_after_ptq_fx(device: torch.device, in_features: int = 4, out_features: int = 8):
    """Build tiny model -> export to FX GraphModule -> PTQ (fx_graph_mode) -> return (model, QuantLinear)."""
    float_model = TinyLinearModel(in_features=in_features, out_features=out_features).to(device).eval()
    example_inputs = (torch.randn(4, in_features, device=device),)
    graph_model = export_for_training(float_model, example_inputs).module()
    graph_model = torch.fx.GraphModule(graph_model, graph_model.graph)

    quantizer = ModelQuantizer(fx_quant_config)
    calib_data = [torch.randn(4, in_features, device=device) for _ in range(6)]
    quantized_model = quantizer.quantize_model(graph_model, calib_data)

    quant_linear = None
    for _, module in quantized_model.named_modules():
        if isinstance(module, QuantLinear):
            quant_linear = module
            break
    assert quant_linear is not None, "PTQ model (fx_graph_mode) should contain at least one QuantLinear"
    return quantized_model, quant_linear


def test_quant_linear_weight_receives_gradient_after_ptq_fx():
    """fx_graph_mode PTQ: QuantLinear with requires_grad=True must receive non-zero weight.grad."""
    device = torch_device
    quantized_model, quant_linear = _get_quant_linear_after_ptq_fx(device)
    in_features = 4

    quant_linear.weight.requires_grad = True
    if quant_linear.bias is not None:
        quant_linear.bias.requires_grad = True

    quantized_model.train()
    x = torch.randn(2, in_features, device=device)
    out = quantized_model(x)
    loss = out.sum()
    loss.backward()

    assert quant_linear.weight.grad is not None, (
        "QuantLinear.weight must receive gradient after backward (PTQ-calibrated model)"
    )
    assert quant_linear.weight.grad.abs().sum().item() > 0, (
        "QuantLinear.weight.grad must be non-zero (gradient flow was broken, e.g. by weight.data)"
    )
    if quant_linear.bias is not None:
        assert quant_linear.bias.grad is not None, "QuantLinear.bias must receive gradient after backward"
        assert quant_linear.bias.grad.abs().sum().item() > 0, "QuantLinear.bias.grad must be non-zero"


def test_quant_linear_weight_updates_with_optimizer_after_ptq_fx():
    """fx_graph_mode PTQ: optimizer.step() must update QuantLinear weight."""
    device = torch_device
    quantized_model, quant_linear = _get_quant_linear_after_ptq_fx(device)
    in_features = 4

    quant_linear.weight.requires_grad = True
    if quant_linear.bias is not None:
        quant_linear.bias.requires_grad = True

    optimizer = torch.optim.SGD(quant_linear.parameters(), lr=0.1)
    weight_before = quant_linear.weight.data.clone()

    quantized_model.train()
    x = torch.randn(2, in_features, device=device)
    out = quantized_model(x)
    loss = out.sum()
    loss.backward()
    optimizer.step()

    assert quant_linear.weight.grad is not None and quant_linear.weight.grad.abs().sum().item() > 0, (
        "Weight gradient must be non-zero for this test to be meaningful"
    )
    weight_after = quant_linear.weight.data
    assert not torch.equal(weight_before, weight_after), (
        "QuantLinear.weight must change after optimizer.step() (training is effective)"
    )


# ---------- eager_mode: model passed directly to quantizer, Linear replaced in-place ----------


def _get_quant_linear_after_ptq_eager(device: torch.device, in_features: int = 4, out_features: int = 8):
    """Build tiny model -> PTQ (eager_mode) -> return (model, QuantLinear)."""
    float_model = TinyLinearModel(in_features=in_features, out_features=out_features).to(device).eval()

    quantizer = ModelQuantizer(eager_quant_config)
    calib_data = [torch.randn(4, in_features, device=device) for _ in range(6)]
    quantized_model = quantizer.quantize_model(float_model, calib_data)

    quant_linear = None
    for _, module in quantized_model.named_modules():
        if isinstance(module, QuantLinear):
            quant_linear = module
            break
    assert quant_linear is not None, "PTQ model (eager_mode) should contain at least one QuantLinear"
    return quantized_model, quant_linear


def test_quant_linear_weight_receives_gradient_after_ptq_eager():
    """Eager_mode PTQ: QuantLinear with requires_grad=True must receive non-zero weight.grad."""
    device = torch_device
    quantized_model, quant_linear = _get_quant_linear_after_ptq_eager(device)
    in_features = 4

    quant_linear.weight.requires_grad = True
    if quant_linear.bias is not None:
        quant_linear.bias.requires_grad = True

    quantized_model.train()
    x = torch.randn(2, in_features, device=device)
    out = quantized_model(x)
    loss = out.sum()
    loss.backward()

    assert quant_linear.weight.grad is not None, (
        "QuantLinear.weight must receive gradient after backward (eager_mode PTQ)"
    )
    assert quant_linear.weight.grad.abs().sum().item() > 0, "QuantLinear.weight.grad must be non-zero (eager_mode)"
    if quant_linear.bias is not None:
        assert quant_linear.bias.grad is not None, "QuantLinear.bias must receive gradient after backward"
        assert quant_linear.bias.grad.abs().sum().item() > 0, "QuantLinear.bias.grad must be non-zero"


def test_quant_linear_weight_updates_with_optimizer_after_ptq_eager():
    """Eager_mode PTQ: optimizer.step() must update QuantLinear weight."""
    device = torch_device
    quantized_model, quant_linear = _get_quant_linear_after_ptq_eager(device)
    in_features = 4

    quant_linear.weight.requires_grad = True
    if quant_linear.bias is not None:
        quant_linear.bias.requires_grad = True

    optimizer = torch.optim.SGD(quant_linear.parameters(), lr=0.1)
    weight_before = quant_linear.weight.data.clone()

    quantized_model.train()
    x = torch.randn(2, in_features, device=device)
    out = quantized_model(x)
    loss = out.sum()
    loss.backward()
    optimizer.step()

    assert quant_linear.weight.grad is not None and quant_linear.weight.grad.abs().sum().item() > 0, (
        "Weight gradient must be non-zero for this test to be meaningful (eager_mode)"
    )
    weight_after = quant_linear.weight.data
    assert not torch.equal(weight_before, weight_after), (
        "QuantLinear.weight must change after optimizer.step() (eager_mode)"
    )


if __name__ == "__main__":
    test_quant_linear_weight_receives_gradient_after_ptq_fx()
    test_quant_linear_weight_updates_with_optimizer_after_ptq_fx()
    test_quant_linear_weight_receives_gradient_after_ptq_eager()
    test_quant_linear_weight_updates_with_optimizer_after_ptq_eager()
    print("finished test")
