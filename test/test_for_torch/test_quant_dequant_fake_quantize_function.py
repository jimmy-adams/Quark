#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import sys

sys.path.append("..")
import quark.torch.kernel  # noqa
import torch
from torch import ops  # type: ignore[attr-defined]
from quark.torch.quantization.config.type import RoundType, Dtype, QSchemeType

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_fp8_quant_dequant():
    input_tensor = torch.rand([1, 7])
    a = ops.quark.quant_fp8_e4m3(input_tensor)
    b = ops.quark.dequant_fp8_e4m3(a).to(input_tensor.dtype)
    c = ops.quark.quant_dequant_fp8_e4m3(input_tensor)
    assert (torch.allclose(b, c))
    print("test_fp8_quant_dequant success!")


def test_int_k_quant_dequant():
    input = torch.randn(1, 3, 64, 64).to(device)
    scale = torch.tensor(0.1112, dtype=torch.float).to(device)
    zero_point = torch.tensor(0, dtype=torch.int32).to(device)
    quant_min = 0
    quant_max = 255

    output = ops.quark.fake_quantize(Dtype.int8.value, input, 1 / scale, zero_point, 1, 0, quant_min, quant_max, RoundType.floor.value, QSchemeType.per_tensor.value)
    output = ops.quark.fake_quantize(Dtype.int8.value, input, 1 / scale, zero_point, 1, 0, quant_min, quant_max, RoundType.round.value, QSchemeType.per_tensor.value)
    output = ops.quark.fake_quantize(Dtype.int8.value, input, 1 / scale, zero_point, 1, 0, quant_min, quant_max, RoundType.half_even.value, QSchemeType.per_tensor.value)
    print("test_int_k_quant_dequant success!")
