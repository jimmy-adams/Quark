#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import pytest

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from quark.torch import ModelQuantizer
from quark.torch.quantization.config.type import Dtype, QSchemeType
from quark.torch.quantization.observer.observer import PerBlockMXObserver
from quark.torch.quantization.config.config import Config, QuantizationSpec, QuantizationConfig

from quark.torch.quantization.utils import reshape_to_blocks, get_dtype_params
from quark.torch.kernel.hw_emulation.hw_emulation_interface import fake_quantize_mx

import math

class SimpleNetwork(nn.Module):
    def __init__(self, num_classes=2):
        super(SimpleNetwork, self).__init__()
        self.fc = nn.Linear(in_features=4, out_features=num_classes)

    def forward(self, x):
        x = self.fc(x)
        return x

input_tensor = torch.ones(1, 4, 4)
class SimpleDataset(Dataset):

    def __init__(self):
        return

    def __len__(self):
        return 2

    def __getitem__(self, _):
        return input_tensor

def create_quantize_run_simple_network(qconfig : QuantizationConfig):
    model = SimpleNetwork()
    model.fc.weight = torch.nn.Parameter(torch.randn([2, 4]))
    model(input_tensor)
    dataset = SimpleDataset()
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
    quant_config = Config(global_quant_config=qconfig)
    quantizer = ModelQuantizer(quant_config)
    quantized_model = quantizer.quantize_model(model, dataloader)
    quantized_model(input_tensor)

valid_configs = [
    (Dtype.mx, False, PerBlockMXObserver, QSchemeType.per_group, Dtype.fp8_e4m3, 1, 4),
]

@pytest.mark.parametrize("dtype, is_dynamic, observer_cls, qscheme, mx_element_dtype, ch_axis, group_size", valid_configs)
def text_mx_valid_config_verification(dtype, is_dynamic, observer_cls, qscheme, mx_element_dtype, ch_axis, group_size):
    MXFP8_PER_BLOCK_SPEC = QuantizationSpec(dtype=dtype, is_dynamic=is_dynamic, observer_cls=observer_cls, qscheme=qscheme, mx_element_dtype=mx_element_dtype, ch_axis=ch_axis, group_size=group_size)
    TEST_WEIGHT = QuantizationConfig(weight=MXFP8_PER_BLOCK_SPEC)
    create_quantize_run_simple_network(TEST_WEIGHT)

def test_mx_block_size_larger_than_tensor():
    MXFP8_PER_BLOCK_SPEC = QuantizationSpec(dtype=Dtype.mx, is_dynamic=False, observer_cls=PerBlockMXObserver, qscheme=QSchemeType.per_group, mx_element_dtype=Dtype.fp8_e4m3, ch_axis=1, group_size=32)
    TEST_WEIGHT = QuantizationConfig(weight=MXFP8_PER_BLOCK_SPEC)
    create_quantize_run_simple_network(TEST_WEIGHT)

invalid_spec_args = [
    (Dtype.int8, 1, 32, Dtype.fp8_e4m3),
    (Dtype.mx, None, 32, Dtype.fp8_e4m3),
    (Dtype.mx, 1, None, Dtype.fp8_e4m3),
    (Dtype.mx, 1, 32, None)
]

@pytest.mark.parametrize("dtype, ch_axis, group_size, mx_element_dtype", invalid_spec_args)
def test_per_block_observer_invalid_arguments(dtype, ch_axis, group_size, mx_element_dtype):
    spec = QuantizationSpec(dtype=dtype, ch_axis=ch_axis, group_size=group_size, mx_element_dtype=mx_element_dtype)
    with pytest.raises(Exception):
        PerBlockMXObserver(qspec=spec)

reshape_args = [
    (torch.Size([10, 10]), 32, 0, torch.Size([10, 1, 32])),  # the output shape is the same as the output is reshaped to have the blocked dimension last
    (torch.Size([10, 10]), 32, 1, torch.Size([10, 1, 32])),
    (torch.Size([10, 10]), 32, 2, None),  # axis is greater than number of axes in tensor
    (torch.Size([10, 10]), 5, 0, torch.Size([10, 2, 5])),  # block size smaller than axis so needs to be tiled - however
    (torch.Size([10, 10]), 5, 1, torch.Size([10, 2, 5]))
]

@pytest.mark.parametrize("tensor_shape, block_size, axis, expected_shape", reshape_args)
def test_mx_reshape_to_blocks(tensor_shape, block_size, axis, expected_shape):
    a = torch.ones(tensor_shape)

    if expected_shape is None:
        with pytest.raises(IndexError):
            reshaped = reshape_to_blocks(a, block_size, axis)
    else:
        reshaped = reshape_to_blocks(a, block_size, axis)
        assert reshaped.shape == expected_shape

def test_mx_reshape_to_blocks_axis0():
    a = torch.ones(10, 10)
    for row_idx in range(10):
        a[row_idx] = a[row_idx] * row_idx

    block_size = 10
    block_a = reshape_to_blocks(a, block_size, 0)

    assert block_a.shape == torch.Size([10, 1, block_size])

    for row_idx in range(10):
        for cell_idx in range(10):
            assert block_a[row_idx, 0, cell_idx] == cell_idx

def test_mx_reshape_to_blocks_axis1():
    a = torch.ones(10, 10)
    for row_idx in range(10):
        a[row_idx] = a[row_idx] * row_idx

    block_size = 10
    block_a = reshape_to_blocks(a, block_size, 1)

    assert block_a.shape == torch.Size([10, 1, block_size])

    for row_idx in range(10):
        for cell_idx in range(10):
            assert block_a[row_idx, 0, cell_idx] == row_idx

def test_mx_reshape_to_blocks_more_detail():
    a = torch.zeros(2, 10)
    for i in range(10):
        a[0, i] = -5 + i
        a[1, i] = 5 - i

    # 'a' should look like this
    # [
    #    [ -5, -4, -3, -2, -1, 0, 1, 2, 3, 4],
    #    [ 5, 4, 3, 2, 1, 0 , -1, -2, -3, -4]
    # ]
    block_size = 5
    reshaped_a = reshape_to_blocks(a, block_size, 1)
    # 'reshaped_a' should look like
    # [
    #    [[ -5, -4, -3, -2, -1], [0, 1, 2, 3, 4]],
    #    [[ 5, 4, 3, 2, 1], [0, -1, -2, -3, -4]]
    # ]
    assert reshaped_a.dim() == 3
    assert reshaped_a.shape[0] == 2
    assert reshaped_a.shape[1] == 2, 'Incorrect number of block tiles'
    assert reshaped_a.shape[2] == block_size

    # first block
    for idx, val in enumerate([-5, -4, -3, -2, -1]):
        assert reshaped_a[0, 0, idx] == val

    # second block
    for idx, val in enumerate([0, 1, 2, 3, 4]):
        assert reshaped_a[0, 1, idx] == val

    # third block
    for idx, val in enumerate([5, 4, 3, 2, 1]):
        assert reshaped_a[1, 0, idx] == val

    # fourth block
    for idx, val in enumerate([0, -1, -2, -3, -4]):
        assert reshaped_a[1, 1, idx] == val

def create_4d_tensor_with_interesting_pattern():
    # let's create a tensor with a nice pattern we can inspect
    # tensor([[[[ 10.,  20.,  30.,  40.],
    #           [ 20.,  40.,  60.,  80.],
    #           [ 30.,  60.,  90., 120.]],
    #           [[110., 120., 130., 140.],
    #           [120., 140., 160., 180.],
    #           [130., 160., 190., 220.]]]])
    result = torch.zeros(1, 2, 3, 4)
    for x0 in range(result.shape[0]):
        for x1 in range(result.shape[1]):
            for x2 in range(result.shape[2]):
                for x3 in range(result.shape[3]):
                    result[x0, x1, x2, x3] = (x3 + 1.0) * (10 * (x2 + 1.0)) + 100.0 * x1
    return result

def test_per_block_simple_scale():
    element_dtype = Dtype.fp8_e4m3

    spec = QuantizationSpec(dtype=Dtype.mx, ch_axis=1, group_size=32, mx_element_dtype=element_dtype)
    observer = PerBlockMXObserver(qspec=spec)

    a = torch.zeros(10, 10)
    for i in range(10):
        a[i, i] = -5 + i

    observer(a)

    _, _, emax = get_dtype_params(Dtype.fp8_e4m3)

    for i in range(10):
        amax = abs(-5 + i)
        if amax != 0:
            scale_val = math.pow(2.0, math.floor(math.log2(amax)) - emax)
        else:
            scale_val = observer.eps
        # these values should be directly representable by floating point so direct comparison is valid here
        scale, _ = observer.calculate_qparams()
        assert scale[i, 0, 0] == scale_val

def test_per_block_scale_tiled():
    a = torch.zeros(2, 10)
    for i in range(10):
        a[0, i] = -5 + i
        a[1, i] = 5 - i

    # a should look like this
    # [
    #    [ -5, -4, -3, -2, -1, 0, 1, 2, 3, 4],
    #    [ 5, 4, 3, 2, 1, 0 , -1, -2, -3, -4]
    # ]
    element_dtype = Dtype.fp8_e4m3
    spec = QuantizationSpec(dtype=Dtype.mx, ch_axis=1, group_size=5, mx_element_dtype=element_dtype)
    observer = PerBlockMXObserver(qspec=spec)
    observer(a)

    _, _, emax = get_dtype_params(Dtype.fp8_e4m3)
    scale, _ = observer.calculate_qparams()
    assert scale[0, 0, 0] == math.pow(2.0, math.floor(math.log2(5)) - emax)
    assert scale[0, 1, 0] == math.pow(2.0, math.floor(math.log2(4)) - emax)
    assert scale[1, 0, 0] == math.pow(2.0, math.floor(math.log2(5)) - emax)
    assert scale[1, 1, 0] == math.pow(2.0, math.floor(math.log2(4)) - emax)

per_block_to_quantize_mx = [
    (1, 8)
]

@pytest.mark.parametrize("axis, block_size", per_block_to_quantize_mx)
def test_per_block_to_fake_quantize_mx(axis, block_size):
    x_orig = create_4d_tensor_with_interesting_pattern()

    element_dtype = Dtype.fp8_e4m3

    spec = QuantizationSpec(dtype=Dtype.mx, ch_axis=axis, group_size=block_size, mx_element_dtype=element_dtype)
    observer = PerBlockMXObserver(qspec=spec)
    observer(x_orig)
    scale, _ = observer.calculate_qparams()
    fake_quantize_mx(x_orig, scale, element_dtype, axis, block_size)

def test_simple_network():
    MXFP8_PER_BLOCK_SPEC = QuantizationSpec(dtype=Dtype.mx, is_dynamic=False, observer_cls=PerBlockMXObserver, qscheme=QSchemeType.per_group, mx_element_dtype=Dtype.fp8_e4m3, ch_axis=1, group_size=32)
    TEST_WEIGHT = QuantizationConfig(weight=MXFP8_PER_BLOCK_SPEC)
    create_quantize_run_simple_network(TEST_WEIGHT)

if __name__ == '__main__':
    # test_per_block_to_fake_quantize_mx(1, 8)
    test_per_block_simple_scale()
