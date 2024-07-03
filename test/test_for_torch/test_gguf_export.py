#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import torch
import os
from quark.torch.export.gguf_export.tensor_convert import convert_to_gguf, convert_from_gguf
from gguf import GGMLQuantizationType
import pytest

def test_convert_to_gguf():
    cur_file_dir = os.path.dirname(__file__)
    test_dir = os.path.dirname(cur_file_dir)
    test_data = torch.load(
        os.path.join(test_dir, "test_data/gguf_test_data.pt"))
    inpt = test_data["inpt"]
    scale = test_data["scale"]
    zero_point = test_data["zero_point"]
    result = test_data["result"]

    # test whether convertion works
    converted_tensor = convert_to_gguf(
        inpt=inpt, scale=scale,
        zero_point=zero_point, gguf_type=GGMLQuantizationType.Q4_1)

    assert result.shape == converted_tensor.shape
    assert (result - converted_tensor).abs().max() == 0

    # test whether gguf type check works
    with pytest.raises(TypeError):
        converted_tensor = convert_to_gguf(
            inpt=inpt, scale=scale,
            zero_point=zero_point, gguf_type=GGMLQuantizationType.Q8_K)

    # test whether tensor shape check works
    with pytest.raises(AssertionError):
        converted_tensor = convert_to_gguf(
            inpt=inpt[:, :-1], scale=scale,
            zero_point=zero_point, gguf_type=GGMLQuantizationType.Q4_1)

        converted_tensor = convert_to_gguf(
            inpt=inpt, scale=scale[:, :-1],
            zero_point=zero_point, gguf_type=GGMLQuantizationType.Q4_1)

        converted_tensor = convert_to_gguf(
            inpt=inpt, scale=scale,
            zero_point=zero_point[:, :-1], gguf_type=GGMLQuantizationType.Q4_1)


def test_convert_from_gguf():
    cur_file_dir = os.path.dirname(__file__)
    test_dir = os.path.dirname(cur_file_dir)
    test_data = torch.load(
        os.path.join(test_dir, "test_data/gguf_test_data.pt"))
    inpt = test_data["inpt"]
    scale = test_data["scale"]
    zero_point = test_data["zero_point"]
    result = test_data["result"]

    # test whether convertion works
    converted_inpt, converted_scale, converted_zp = convert_from_gguf(
        inpt=result, gguf_type=GGMLQuantizationType.Q4_1)

    assert scale.shape == converted_scale.shape
    assert (scale - converted_scale).abs().max() == 0

    assert zero_point.shape == converted_zp.shape
    assert (zero_point - converted_zp.round()).abs().max() == 0

    block_size = 32
    origin_shape = inpt.shape
    inpt = inpt.reshape(-1, block_size)
    scale = scale.reshape(-1, 1)
    zero_point = zero_point.reshape(-1, 1)

    min_val = -scale * zero_point
    scale_inverse = (1 / scale).masked_fill(scale == 0.0, 0)
    quant_inpt = torch.round((inpt - min_val) * scale_inverse).to(torch.uint8).clamp(0, 15)
    dequant_inpt = quant_inpt.to(torch.float32) * scale.to(torch.float32) + min_val.to(torch.float32)
    dequant_inpt = dequant_inpt.reshape(origin_shape)

    assert dequant_inpt.shape == converted_inpt.shape
    assert torch.allclose(dequant_inpt, converted_inpt, atol=1e-3, rtol=1e-3)

    # assert inpt.shape == converted_inpt.shape
    # assert (inpt - converted_inpt).abs().max() == 0

    # test whether gguf type check works
    with pytest.raises(TypeError):
        converted_inpt, converted_scale, converted_zp = convert_from_gguf(
            inpt=result, gguf_type=GGMLQuantizationType.Q8_K)

    # test whether tensor shape check works
    with pytest.raises(AssertionError):
        converted_inpt, converted_scale, converted_zp = convert_from_gguf(
            inpt=result[:, :-1], gguf_type=GGMLQuantizationType.Q4_1)
