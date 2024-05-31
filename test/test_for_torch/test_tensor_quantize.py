#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import torch
from quark.torch.quantization.config.type import Dtype, ScaleType, RoundType, QSchemeType
from quark.torch.quantization.config.config import QuantizationSpec
from quark.torch.quantization.observer.observer import PerTensorMinMaxObserver, PerChannelMinMaxObserver
from quark.torch.quantization.tensor_quantize import FakeQuantize

input_tensor = torch.tensor([[0.6191, 0.7309, 0.3578, 0.8316, 0.5851, 0.2182, 0.9903, 0.2811, 0.0726, 0.3206],
                             [0.7251, 0.3405, 0.0916, 0.1509, 0.7608, 0.1274, 0.8781, 0.1523, 0.4676, 0.9383],
                             [0.6402, 0.9676, 0.4585, 0.7609, 0.9124, 0.3023, 0.7049, 0.8500, 0.4799, 0.1849],
                             [0.8534, 0.9870, 0.0381, 0.0680, 0.2642, 0.8987, 0.6815, 0.8725, 0.9522, 0.0837],
                             [0.1448, 0.5640, 0.0564, 0.5648, 0.5244, 0.7106, 0.2336, 0.4107, 0.7222, 0.7721],
                             [0.3156, 0.2894, 0.5143, 0.9863, 0.4379, 0.8379, 0.1246, 0.1268, 0.3579, 0.4660],
                             [0.5908, 0.8586, 0.8974, 0.5856, 0.5473, 0.2334, 0.1024, 0.9793, 0.8940, 0.2232],
                             [0.9779, 0.0856, 0.7413, 0.0988, 0.6105, 0.6858, 0.5405, 0.7468, 0.7344, 0.7093],
                             [0.3523, 0.9880, 0.0434, 0.8566, 0.3969, 0.2502, 0.3937, 0.0752, 0.1865, 0.8141],
                             [0.0093, 0.2886, 0.2003, 0.2778, 0.7022, 0.0261, 0.7897, 0.2308, 0.6554, 0.3933]])

def process_int_per_tensor_quantize(quantization_spec, device, scale, zero_point):

    fake_quantize = FakeQuantize(quantization_spec)
    fake_quantize.observer_enabled = torch.tensor([1], dtype=torch.uint8)
    fake_quantize.scale = scale.to(device)
    fake_quantize.zero_point = zero_point.to(device)
    global input_tensor
    input_tensor = input_tensor.to(device)
    output_tensor = fake_quantize(input_tensor)
    golden_tensor = torch.fake_quantize_per_tensor_affine(  # type: ignore[attr-defined]
                        input_tensor, fake_quantize.scale, fake_quantize.zero_point.to(torch.int), -128, 127)
    assert torch.equal(output_tensor, golden_tensor)

def test_int_per_tensor_quantize_cpu():
    DEFAULT_INT8_PER_TENSOR_SYM_SPEC = QuantizationSpec(dtype=Dtype.int8,
                                                        qscheme=QSchemeType.per_tensor,
                                                        observer_cls=PerTensorMinMaxObserver,
                                                        symmetric=False,
                                                        scale_type=ScaleType.float,
                                                        round_method=RoundType.half_even,
                                                        is_dynamic=False)
    scale = torch.tensor([13.3567])
    zero_point = torch.tensor([2])
    process_int_per_tensor_quantize(DEFAULT_INT8_PER_TENSOR_SYM_SPEC, torch.device("cpu"), scale, zero_point)

def test_int_per_tensor_quantize_cuda():
    if torch.cuda.is_available():
        DEFAULT_INT8_PER_TENSOR_SYM_SPEC = QuantizationSpec(dtype=Dtype.int8,
                                                            qscheme=QSchemeType.per_tensor,
                                                            observer_cls=PerTensorMinMaxObserver,
                                                            symmetric=False,
                                                            scale_type=ScaleType.float,
                                                            round_method=RoundType.half_even,
                                                            is_dynamic=False)
        scale = torch.tensor([13.3567])
        zero_point = torch.tensor([2])
        process_int_per_tensor_quantize(DEFAULT_INT8_PER_TENSOR_SYM_SPEC, torch.device("cuda"), scale, zero_point)

def process_int_per_channel_quantize(quantization_spec, device, scale, zero_point):

    fake_quantize = FakeQuantize(quantization_spec)
    fake_quantize.observer_enabled = torch.tensor([1], dtype=torch.uint8)
    fake_quantize.scale = scale.to(device)
    fake_quantize.zero_point = zero_point.to(device)
    global input_tensor
    input_tensor = input_tensor.to(device)
    output_tensor = fake_quantize(input_tensor)
    golden_tensor = torch.fake_quantize_per_channel_affine(  # type: ignore[attr-defined]
                        input_tensor, fake_quantize.scale, fake_quantize.zero_point.to(torch.int), 1, -128, 127)
    assert torch.equal(output_tensor, golden_tensor)

def test_int_per_channel_quantize_cpu():
    DEFAULT_INT8_PER_TENSOR_SYM_SPEC = QuantizationSpec(dtype=Dtype.int8,
                                                        qscheme=QSchemeType.per_channel,
                                                        observer_cls=PerChannelMinMaxObserver,
                                                        symmetric=False,
                                                        scale_type=ScaleType.float,
                                                        round_method=RoundType.half_even,
                                                        ch_axis=1,
                                                        is_dynamic=False)
    scale = torch.tensor([4.0624, 5.7138, 7.5172, 9.7354, 6.5853, 2.2768, 1.7770, 0.7387, 1.3623, 5.6237])
    zero_point = torch.tensor([2, 3, 2, 1, 4, 1, 0, 2, 6, 1])
    process_int_per_channel_quantize(DEFAULT_INT8_PER_TENSOR_SYM_SPEC, torch.device("cpu"), scale, zero_point)

def test_int_per_channel_quantize_cuda():
    if torch.cuda.is_available():
        DEFAULT_INT8_PER_TENSOR_SYM_SPEC = QuantizationSpec(dtype=Dtype.int8,
                                                            qscheme=QSchemeType.per_channel,
                                                            observer_cls=PerChannelMinMaxObserver,
                                                            symmetric=False,
                                                            scale_type=ScaleType.float,
                                                            round_method=RoundType.half_even,
                                                            ch_axis=1,
                                                            is_dynamic=False)
        scale = torch.tensor([4.0624, 5.7138, 7.5172, 9.7354, 6.5853, 2.2768, 1.7770, 0.7387, 1.3623, 5.6237])
        zero_point = torch.tensor([2, 3, 2, 1, 4, 1, 0, 2, 6, 1])
        process_int_per_channel_quantize(DEFAULT_INT8_PER_TENSOR_SYM_SPEC, torch.device("cuda"), scale, zero_point)

def process_fp8_per_tensor_quantize(quantization_spec, device, scale, zero_point):

    fake_quantize = FakeQuantize(quantization_spec)
    fake_quantize.observer_enabled = torch.tensor([1], dtype=torch.uint8)
    fake_quantize.scale = scale.to(device)
    fake_quantize.zero_point = zero_point.to(device)
    global input_tensor
    input_tensor = input_tensor.to(device)
    output_tensor = fake_quantize(input_tensor)

    input_origin_type = input_tensor.dtype
    golden_tensor = input_tensor / fake_quantize.scale
    golden_tensor = torch.clamp(golden_tensor, min=-448, max=448)
    golden_tensor = golden_tensor.to(torch.float8_e4m3fn).to(input_origin_type) * fake_quantize.scale

    assert torch.equal(output_tensor, golden_tensor)

def test_fp8_per_tensor_quantize_cpu():
    DEFAULT_FP8_PER_TENSOR_SYM_SPEC = QuantizationSpec(dtype=Dtype.fp8_e4m3,
                                                       qscheme=QSchemeType.per_tensor,
                                                       observer_cls=PerTensorMinMaxObserver,
                                                       symmetric=True,
                                                       scale_type=ScaleType.float,
                                                       round_method=RoundType.half_even,
                                                       is_dynamic=False)
    scale = torch.tensor([13.3567])
    zero_point = torch.tensor([0])
    process_fp8_per_tensor_quantize(DEFAULT_FP8_PER_TENSOR_SYM_SPEC, torch.device("cpu"), scale, zero_point)

def test_fp8_per_tensor_quantize_cuda():
    if torch.cuda.is_available():
        DEFAULT_FP8_PER_TENSOR_SYM_SPEC = QuantizationSpec(
                                                        dtype=Dtype.fp8_e4m3,
                                                        qscheme=QSchemeType.per_tensor,
                                                        observer_cls=PerTensorMinMaxObserver,
                                                        symmetric=True,
                                                        scale_type=ScaleType.float,
                                                        round_method=RoundType.half_even,
                                                        is_dynamic=False)
        scale = torch.tensor([13.3567])
        zero_point = torch.tensor([0])
        process_fp8_per_tensor_quantize(DEFAULT_FP8_PER_TENSOR_SYM_SPEC, torch.device("cuda"), scale, zero_point)

test_fp8_per_tensor_quantize_cuda()
