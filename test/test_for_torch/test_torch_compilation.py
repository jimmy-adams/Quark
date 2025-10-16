#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import copy
import multiprocessing as mp
import os
import tempfile

import pytest
import torch
import torch.nn as nn
from torch._dynamo.utils import get_metrics_context
from torch._functorch.aot_autograd import aot_module_simplified
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from quark.shares.utils.testing_utils import torch_device
from quark.torch import ModelQuantizer
from quark.torch.quantization.config.config import (
    Config,
    FP8E4M3PerTensorSpec,
    FP8E5M2PerTensorSpec,
    Int4PerTensorSpec,
    Int8PerChannelSpec,
    OCP_MXFP4Spec,
    QLayerConfig,
    QTensorConfig,
)
from quark.torch.quantization.config.type import Dtype, QSchemeType, RoundType, ScaleType
from quark.torch.quantization.observer.observer import (
    PerBlockMXObserver,
    PerChannelMinMaxObserver,
    PerGroupMinMaxObserver,
    PerTensorMinMaxObserver,
)


class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.fc1 = nn.Linear(10, 20)
        self.fc2 = nn.Linear(20, 1)

    def forward(self, x):
        x = self.fc1(x)
        x = torch.relu(x)
        x = self.fc2(x)
        x = torch.sum(x)
        return x


def quantize_and_compile_model(device, weight_spec: QTensorConfig, activation_spec: QTensorConfig):
    model = SimpleModel().to(device)
    input_data = torch.randn(100, 10).to(device)
    calib_dataloader = DataLoader(input_data, batch_size=10, shuffle=True)

    global_quant_config = QLayerConfig(weight=weight_spec, input_tensors=activation_spec)
    quant_config = Config(global_quant_config=global_quant_config)

    quantizer = ModelQuantizer(quant_config)
    quant_model = quantizer.quantize_model(model, calib_dataloader)

    input_data = torch.randn(10, 10).to(device)

    with torch.no_grad():
        output1 = quant_model(input_data)

        # Freeze quantized model
        frozen_quant_model = quantizer.freeze(quant_model)

        output2 = frozen_quant_model(input_data)

    # Test the result is same after freeze
    assert torch.equal(output1, output2)

    def custom_backend(gm, sample_inputs):
        def custom_compiler(gm, sample_inputs):
            print("Model graph with custom_backend:")
            # gm.print_readable() # enable this line if you want to see readable graph with node dtype
            print(gm.graph)
            # <implement your backend here>
            return gm

        # helper function to run AOTAutograd manually
        return aot_module_simplified(
            gm,
            sample_inputs,
            # decompositions=decompositions,
            fw_compiler=custom_compiler,
        )

    frozen_quant_model = torch.compile(backend=custom_backend)(frozen_quant_model)

    with torch.no_grad():
        output2 = frozen_quant_model(input_data)

    # Test the result is same after compilation
    assert torch.equal(output1, output2)


def test_int_per_tensor_for_torch_compile():
    weight_spec = QTensorConfig(
        dtype=Dtype.int8,
        qscheme=QSchemeType.per_tensor,
        observer_cls=PerTensorMinMaxObserver,
        symmetric=True,
        scale_type=ScaleType.float,
        round_method=RoundType.half_even,
        is_dynamic=False,
    )

    quantize_and_compile_model(torch_device, weight_spec=weight_spec, activation_spec=weight_spec)


def test_int_per_channel_for_torch_compile():
    weight_spec = QTensorConfig(
        dtype=Dtype.int8,
        qscheme=QSchemeType.per_channel,
        observer_cls=PerChannelMinMaxObserver,
        symmetric=True,
        scale_type=ScaleType.float,
        ch_axis=1,
        round_method=RoundType.half_even,
        is_dynamic=False,
    )
    quantize_and_compile_model(torch_device, weight_spec=weight_spec, activation_spec=weight_spec)


def test_int_per_group_for_torch_compile():
    weight_spec = QTensorConfig(
        dtype=Dtype.int8,
        qscheme=QSchemeType.per_group,
        observer_cls=PerGroupMinMaxObserver,
        symmetric=True,
        scale_type=ScaleType.float,
        ch_axis=1,
        group_size=2,
        round_method=RoundType.half_even,
        is_dynamic=False,
    )

    activation_spec = copy.deepcopy(weight_spec)
    activation_spec.is_dynamic = True

    quantize_and_compile_model(torch_device, weight_spec=weight_spec, activation_spec=activation_spec)


@pytest.mark.parametrize(
    "dtype",
    [
        (Dtype.fp8_e4m3),
        (Dtype.fp8_e5m2),
    ],
)
def test_fp8_per_tensor_for_torch_compile(dtype):
    weight_spec = QTensorConfig(
        dtype=dtype,
        qscheme=QSchemeType.per_tensor,
        observer_cls=PerTensorMinMaxObserver,
        symmetric=True,
        scale_type=ScaleType.float,
        round_method=RoundType.half_even,
        is_dynamic=False,
    )
    quantize_and_compile_model(torch_device, weight_spec=weight_spec, activation_spec=weight_spec)


@pytest.mark.parametrize(
    "dtype,element_dtype",
    [
        (Dtype.mx6, None),
        (Dtype.mx9, None),
        (Dtype.mx, Dtype.int8),
        (Dtype.mx, Dtype.fp8_e4m3),
        (Dtype.mx, Dtype.fp8_e5m2),
        (Dtype.mx, Dtype.fp6_e2m3),
        (Dtype.mx, Dtype.fp6_e3m2),
        (Dtype.mx, Dtype.fp4),
    ],
)
def test_mx_for_torch_compile(dtype, element_dtype):
    weight_spec = QTensorConfig(
        dtype=dtype,
        mx_element_dtype=element_dtype,
        qscheme=QSchemeType.per_group,
        observer_cls=PerBlockMXObserver,
        ch_axis=-1,
        group_size=16,
        round_method=RoundType.half_even,
        is_dynamic=False,
        scale_calculation_mode="floor",
    )

    activation_spec = copy.deepcopy(weight_spec)
    activation_spec.is_dynamic = True

    quantize_and_compile_model(torch_device, weight_spec=weight_spec, activation_spec=activation_spec)


def test_recompilations():
    torch.compiler.reset()
    torch._dynamo.reset()

    torch._logging.set_logs(recompiles=True)

    weight_specs = [
        FP8E4M3PerTensorSpec(observer_method="min_max", is_dynamic=False).to_quantization_spec(),
        FP8E5M2PerTensorSpec(observer_method="min_max", is_dynamic=False).to_quantization_spec(),
        Int4PerTensorSpec(
            observer_method="min_max", symmetric=True, scale_type="float", round_method="half_even", is_dynamic=False
        ).to_quantization_spec(),
        Int8PerChannelSpec(
            symmetric=True, scale_type="float", round_method="half_even", ch_axis=0, is_dynamic=False
        ).to_quantization_spec(),
        OCP_MXFP4Spec(ch_axis=-1, is_dynamic=False, scale_calculation_mode="even").to_quantization_spec(),
    ]

    act_specs = [
        FP8E4M3PerTensorSpec(observer_method="min_max", is_dynamic=True).to_quantization_spec(),
        FP8E5M2PerTensorSpec(observer_method="min_max", is_dynamic=True).to_quantization_spec(),
        Int8PerChannelSpec(
            symmetric=True, scale_type="float", round_method="half_even", ch_axis=0, is_dynamic=True
        ).to_quantization_spec(),
        Int4PerTensorSpec(
            observer_method="min_max", symmetric=True, scale_type="float", round_method="half_even", is_dynamic=True
        ).to_quantization_spec(),
        OCP_MXFP4Spec(ch_axis=-1, is_dynamic=True, scale_calculation_mode="even").to_quantization_spec(),
    ]

    model_id = "trl-internal-testing/tiny-random-LlamaForCausalLM"

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    for weight_spec in weight_specs:
        for activation_spec in act_specs:
            print(f"\n\n\n\n----- weight_spec: {weight_spec}, activation_spec: {activation_spec}")
            model = AutoModelForCausalLM.from_pretrained(model_id)
            model = model.to(torch_device)

            global_quant_config = QLayerConfig(weight=weight_spec, input_tensors=activation_spec)
            quant_config = Config(global_quant_config=global_quant_config, exclude=["lm_head"])

            quantizer = ModelQuantizer(quant_config)
            model = quantizer.quantize_model(model)

            model = model.eval()

            prompt = "this is me here"
            with torch.no_grad():
                for seqlen in [50, 1, 2, 3, 4, 8, 12, 5, 100]:
                    for bs in [1, 2, 3, 4, 16, 5, 32]:
                        inp = tokenizer([prompt * seqlen] * bs, return_tensors="pt").to(torch_device)

                        assert inp["input_ids"].shape[0] == bs

                        with torch.no_grad():
                            res = model(**inp)

    metrics = get_metrics_context()._metrics

    print("dynamo metrics", metrics)

    recompilation_count = metrics["cache_size"]

    assert recompilation_count <= 18
