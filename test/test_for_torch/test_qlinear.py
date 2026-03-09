#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from quark.common.utils.testing_utils import torch_device
from quark.torch import ModelQuantizer
from quark.torch.quantization import AutoSmoothQuantConfig, Int8PerTensorSpec, QConfig, QLayerConfig
from quark.torch.quantization.nn.modules.quantize_linear import QLoRaQuantLinear, QuantLinear
from quark.torch.quantization.tensor_quantize import FakeQuantizeBase

INT8_PER_TENSOR_SPEC = Int8PerTensorSpec(is_dynamic=False).to_quantization_spec()

DEFAULT_W_INT8_A_INT8_PER_TENSOR_CONFIG = QLayerConfig(
    input_tensors=INT8_PER_TENSOR_SPEC,
    weight=INT8_PER_TENSOR_SPEC,
    bias=INT8_PER_TENSOR_SPEC,
    output_tensors=INT8_PER_TENSOR_SPEC,
)


class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv = nn.Conv2d(in_channels=1, out_channels=2, kernel_size=3, stride=1, padding=1)
        self.fc = nn.Linear(in_features=64, out_features=num_classes)

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x


input_tensor = torch.randn(1, 64, 64)


def test_net():
    class MyDataset(Dataset):
        def __init__(self):
            return

        def __len__(self):
            return 2

        def __getitem__(self, index):
            return input_tensor

    model = SimpleCNN(num_classes=10)
    dataset = MyDataset()
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
    quant_config = QConfig(global_quant_config=DEFAULT_W_INT8_A_INT8_PER_TENSOR_CONFIG)
    quantizer = ModelQuantizer(quant_config)
    quant_model = quantizer.quantize_model(model, dataloader)

    assert (
        hasattr(quant_model.fc, "_input_quantizer")
        and hasattr(quant_model.fc, "_weight_quantizer")
        and hasattr(quant_model.fc, "_bias_quantizer")
        and hasattr(quant_model.fc, "_output_quantizer")
    )


def test_quantlinear_eq_qloraquantlinear():
    empty_quant_config = QLayerConfig()
    in_feature = 128
    out_feature = 256
    qlinear = (
        QuantLinear(
            in_feature,
            out_feature,
            device=torch_device,
            bias=True,
            quant_config=empty_quant_config,
        )
        .to(torch_device)
        .to(torch.bfloat16)
    )
    qlinear.weight.data = torch.ones_like(qlinear.weight.data)

    qloralinear = (
        QLoRaQuantLinear(
            in_feature,
            out_feature,
            device=torch_device,
            bias=True,
            quant_config=empty_quant_config,
        )
        .to(torch_device)
        .to(torch.bfloat16)
    )

    qloralinear.weight.data = qlinear.weight.data
    qloralinear.bias.data = qlinear.bias.data

    example_inputs = torch.ones(1, 128).to(torch_device).to(torch.bfloat16)

    qlinear(example_inputs)
    qloralinear(example_inputs)
    qloralinear.active_adapters = True
    qloralinear(example_inputs)


@pytest.mark.parametrize("algo", [pytest.param(val, id=f"algo:{val}") for val in ["autosmoothquant", None]])
def test_quantizer_enabled_disabled(monkeypatch, algo: None | str):
    config = AutoConfig.from_pretrained("trl-internal-testing/tiny-random-LlamaForCausalLM")
    model = AutoModelForCausalLM.from_config(config)

    int8_act_spec = Int8PerTensorSpec(is_dynamic=True).to_quantization_spec()
    int8_weight_spec = Int8PerTensorSpec(is_dynamic=False).to_quantization_spec()

    layer_config = QLayerConfig(
        input_tensors=int8_act_spec,
        weight=int8_weight_spec,
    )

    if algo == "autosmoothquant":
        algo_config = [AutoSmoothQuantConfig(model_decoder_layers="model.layers", scaling_layers=[])]
    else:
        algo_config = []

    text = "Hello, how are you?"
    tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-random-LlamaForCausalLM")
    tokenized_outputs = tokenizer(text, return_tensors="pt")
    calib_dataloader = DataLoader(tokenized_outputs["input_ids"])

    original_method = ModelQuantizer._do_calibration

    def patched_method(self, model, dataloader):
        model = original_method(self, model, dataloader)
        for name, module in model.named_modules():
            if isinstance(module, FakeQuantizeBase):
                assert module.is_fake_quant_enabled

                if "_weight_quantizer" not in name:
                    assert module.is_dynamic
                    assert module.observer_enabled

        return model

    monkeypatch.setattr(ModelQuantizer, "_do_calibration", patched_method)

    quant_config = QConfig(global_quant_config=layer_config, algo_config=algo_config)
    quantizer = ModelQuantizer(quant_config)
    _ = quantizer.quantize_model(model, calib_dataloader)


# =============================================================================
# Tests for QuantLinear pre-quantized model support
# =============================================================================


class FakeCompressedLinear(nn.Module):
    """Minimal fake CompressedLinear for unit-testing QuantLinear.from_prequantized."""

    def __init__(self, in_features: int = 64, out_features: int = 32, bias: bool = False) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.randn(out_features, in_features).to(torch.float8_e4m3fn))
        self.bias = nn.Parameter(torch.randn(out_features)) if bias else None
        self.weight_scale = torch.ones(out_features, 1)
        self.weight_zero_point = None
        self.weight_shape = None
        self.weight_g_idx = None


class TestQuantLinearPrequantized:
    """Tests for QuantLinear extensions supporting pre-quantized models."""

    def test_from_prequantized(self) -> None:
        """from_prequantized creates QuantLinear with correct attributes and bias handling."""
        from unittest.mock import patch

        from quark.torch.quantization.inverse_quantizer import CompressedLinearInverseQuantizer

        for has_bias in (False, True):
            fake = FakeCompressedLinear(64, 32, bias=has_bias)
            with patch(
                "quark.torch.quantization.inverse_quantizer.create_inverse_quantizer",
                return_value=CompressedLinearInverseQuantizer(fake),
            ):
                ql = QuantLinear.from_prequantized(fake, QLayerConfig())

            assert isinstance(ql, QuantLinear)
            assert ql.is_prequantized is True
            assert ql.in_features == 64 and ql.out_features == 32
            assert (ql.bias is not None) == has_bias

    def test_get_quant_weight_and_dequantized_weight(self) -> None:
        """get_quant_weight and get_dequantized_weight use inverse quantizer for pre-quantized;
        get_dequantized_weight returns self.weight for normal QuantLinear."""
        from unittest.mock import MagicMock, patch

        fake = FakeCompressedLinear(64, 32)
        mock_inv = MagicMock()
        mock_inv.dequantize.return_value = torch.randn(32, 64, dtype=torch.float32)

        with patch(
            "quark.torch.quantization.inverse_quantizer.create_inverse_quantizer",
            return_value=mock_inv,
        ):
            ql = QuantLinear.from_prequantized(fake, QLayerConfig())

        # Pre-quantized path
        result = ql.get_quant_weight(ql.weight)
        assert result.dtype in (torch.float16, torch.bfloat16, torch.float32)
        dequant = ql.get_dequantized_weight()
        assert dequant.shape == (32, 64)
        assert mock_inv.dequantize.call_count == 2

        # Normal QuantLinear path: get_dequantized_weight returns self.weight directly
        normal = QuantLinear(64, 32, device=torch.device("cpu"), bias=True, quant_config=QLayerConfig())
        assert normal.is_prequantized is False
        assert normal.get_dequantized_weight().data_ptr() == normal.weight.data_ptr()
