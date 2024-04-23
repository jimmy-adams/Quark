#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import sys

sys.path.append("..")
import quark.torch.kernel  # noqa
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_fp8_quant_dequant():
    input_tensor = torch.rand([1, 7])
    a = torch.ops.quant_scope.quant_fp8_e4m3(input_tensor)
    b = torch.ops.quant_scope.dequant_fp8_e4m3(a).to(input_tensor.dtype)
    c = torch.ops.quant_scope.quant_dequant_fp8_e4m3(input_tensor)
    assert (torch.allclose(b, c))
    print("test_fp8_quant_dequant success!")


def test_int_k_quant_dequant():
    input = torch.randn(1, 3, 64, 64).to(device)
    scale = torch.tensor(0.1112, dtype=torch.float).to(device)
    zero_point = torch.tensor(0, dtype=torch.int32).to(device)
    quant_min = 0
    quant_max = 255
    output = torch.ops.quant_scope.fake_quantize_per_tensor_affine(input,
                                                                   1 / scale,
                                                                   zero_point=zero_point,
                                                                   quant_min=quant_min,
                                                                   quant_max=quant_max,
                                                                   round_mode=quark.kernel.RoundMode.FLOOR)
    output = torch.ops.quant_scope.fake_quantize_per_tensor_affine(input,
                                                                   1 / scale,
                                                                   zero_point=zero_point,
                                                                   quant_min=quant_min,
                                                                   quant_max=quant_max,
                                                                   round_mode=quark.kernel.RoundMode.ROUND)
    output = torch.ops.quant_scope.fake_quantize_per_tensor_affine(input,
                                                                   1 / scale,
                                                                   zero_point=zero_point,
                                                                   quant_min=quant_min,
                                                                   quant_max=quant_max,
                                                                   round_mode=quark.kernel.RoundMode.NEARBYINT)
    print("test_int_k_quant_dequant success!")
