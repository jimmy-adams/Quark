#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import math
from functools import partial
import pytest

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from quark.torch import ModelQuantizer
from quark.torch.quantization.config.type import Dtype, QSchemeType, RoundType
from quark.torch.quantization.observer.observer import PerBlockMXObserver
from quark.torch.quantization.config.config import Config, QuantizationSpec, QuantizationConfig

from quark.torch.quantization.utils import reshape_to_blocks, get_dtype_params
from quark.torch.kernel.hw_emulation.hw_emulation_interface import fake_quantize_mx


class SimpleNetwork(nn.Module):

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, stride=1, padding=1, bias=False)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=1, kernel_size=3, stride=1, padding=1, bias=False)
        self.fc1 = nn.Linear(8 * 8, 32)
        self.fc2 = nn.Linear(32, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(-1, 8 * 8)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x


input_tensor = torch.ones(1, 3, 32, 32)


class SimpleDataset(Dataset):

    def __init__(self):
        return

    def __len__(self):
        return 2

    def __getitem__(self, _):
        return input_tensor.squeeze(0)


def create_quantize_run_simple_network(config: Config):
    model = SimpleNetwork()
    model(input_tensor)
    dataset = SimpleDataset()
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
    quantizer = ModelQuantizer(config)
    quantized_model = quantizer.quantize_model(model, dataloader)
    quantized_model(input_tensor)


valid_configs = [
    (Dtype.mx, False, PerBlockMXObserver, QSchemeType.per_group, Dtype.fp8_e4m3, 4, True),
    (Dtype.mx, False, PerBlockMXObserver, QSchemeType.per_group, Dtype.fp8_e4m3, 4, False),
    (Dtype.mx, False, PerBlockMXObserver, QSchemeType.per_group, Dtype.fp8_e4m3, 32, True),
    (Dtype.mx, False, PerBlockMXObserver, QSchemeType.per_group, Dtype.fp8_e4m3, 32, False),
    (Dtype.mx, False, PerBlockMXObserver, QSchemeType.per_group, Dtype.fp8_e5m2, 4, True),
    (Dtype.mx, False, PerBlockMXObserver, QSchemeType.per_group, Dtype.fp8_e5m2, 4, False),
    (Dtype.mx, False, PerBlockMXObserver, QSchemeType.per_group, Dtype.fp8_e5m2, 32, True),
    (Dtype.mx, False, PerBlockMXObserver, QSchemeType.per_group, Dtype.fp8_e5m2, 32, False),
    (Dtype.mx, False, PerBlockMXObserver, QSchemeType.per_group, Dtype.fp6_e2m3, 4, True),
    (Dtype.mx, False, PerBlockMXObserver, QSchemeType.per_group, Dtype.fp6_e2m3, 4, False),
    (Dtype.mx, False, PerBlockMXObserver, QSchemeType.per_group, Dtype.fp6_e2m3, 32, True),
    (Dtype.mx, False, PerBlockMXObserver, QSchemeType.per_group, Dtype.fp6_e2m3, 32, False),
    (Dtype.mx, False, PerBlockMXObserver, QSchemeType.per_group, Dtype.fp6_e3m2, 4, True),
    (Dtype.mx, False, PerBlockMXObserver, QSchemeType.per_group, Dtype.fp6_e3m2, 4, False),
    (Dtype.mx, False, PerBlockMXObserver, QSchemeType.per_group, Dtype.fp6_e3m2, 32, True),
    (Dtype.mx, False, PerBlockMXObserver, QSchemeType.per_group, Dtype.fp6_e3m2, 32, False),
    (Dtype.mx, False, PerBlockMXObserver, QSchemeType.per_group, Dtype.fp4, 4, True),
    (Dtype.mx, False, PerBlockMXObserver, QSchemeType.per_group, Dtype.fp4, 4, False),
    (Dtype.mx, False, PerBlockMXObserver, QSchemeType.per_group, Dtype.fp4, 32, True),
    (Dtype.mx, False, PerBlockMXObserver, QSchemeType.per_group, Dtype.fp4, 32, False),
    (Dtype.mx, False, PerBlockMXObserver, QSchemeType.per_group, Dtype.int8, 4, True),
    (Dtype.mx, False, PerBlockMXObserver, QSchemeType.per_group, Dtype.int8, 4, False),
    (Dtype.mx, False, PerBlockMXObserver, QSchemeType.per_group, Dtype.int8, 32, True),
    (Dtype.mx, False, PerBlockMXObserver, QSchemeType.per_group, Dtype.int8, 32, False),
    (Dtype.mx6, False, PerBlockMXObserver, QSchemeType.per_group, None, 16, True),
    (Dtype.mx6, False, PerBlockMXObserver, QSchemeType.per_group, None, 16, False),
    (Dtype.mx9, False, PerBlockMXObserver, QSchemeType.per_group, None, 16, True),
    (Dtype.mx9, False, PerBlockMXObserver, QSchemeType.per_group, None, 16, False),
]


@pytest.mark.parametrize("dtype, is_dynamic, observer_cls, qscheme, mx_element_dtype, group_size, weight_only",
                         valid_configs)
def test_mx_valid_config_verification(dtype, is_dynamic, observer_cls, qscheme, mx_element_dtype, group_size,
                                      weight_only):
    partial_spec = partial(QuantizationSpec,
                           dtype=dtype,
                           is_dynamic=is_dynamic,
                           observer_cls=observer_cls,
                           qscheme=qscheme,
                           mx_element_dtype=mx_element_dtype,
                           group_size=group_size,
                           round_method=RoundType.half_even)
    if weight_only:
        linear_config = QuantizationConfig(weight=partial_spec(ch_axis=-1))
        conv_config = QuantizationConfig(weight=partial_spec(ch_axis=1))
    else:
        linear_config = QuantizationConfig(input_tensors=partial_spec(ch_axis=-1), weight=partial_spec(ch_axis=-1))
        conv_config = QuantizationConfig(input_tensors=partial_spec(ch_axis=1), weight=partial_spec(ch_axis=1))
    config = Config(global_quant_config=QuantizationConfig(),
                    layer_type_quant_config={
                        nn.Linear: linear_config,
                        nn.Conv2d: conv_config
                    })
    create_quantize_run_simple_network(config)


invalid_spec_args = [(Dtype.int8, 1, 32, Dtype.fp8_e4m3), (Dtype.mx, None, 32, Dtype.fp8_e4m3),
                     (Dtype.mx, 1, None, Dtype.fp8_e4m3), (Dtype.mx, 1, 32, None), (Dtype.mx6, 1, None, None),
                     (Dtype.mx9, 1, None, None)]


@pytest.mark.parametrize("dtype, ch_axis, group_size, mx_element_dtype", invalid_spec_args)
def test_per_block_observer_invalid_arguments(dtype, ch_axis, group_size, mx_element_dtype):
    spec = QuantizationSpec(dtype=dtype, ch_axis=ch_axis, group_size=group_size, mx_element_dtype=mx_element_dtype)
    with pytest.raises(Exception):
        PerBlockMXObserver(qspec=spec)


reshape_args = [
    (torch.Size([10, 10]), 32, 0,
     torch.Size([10, 1,
                 32])),  # the output shape is the same as the output is reshaped to have the blocked dimension last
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


per_block_to_quantize_mx = [(Dtype.int8, 1, 8), (Dtype.fp8_e4m3, 1, 8), (Dtype.fp8_e5m2, 1, 8), (Dtype.fp6_e3m2, 1, 8),
                            (Dtype.fp6_e2m3, 1, 8), (Dtype.fp4, 1, 8)]


@pytest.mark.parametrize("element_dtype, axis, block_size", per_block_to_quantize_mx)
def test_per_block_to_fake_quantize_mx(element_dtype, axis, block_size):
    x_orig = create_4d_tensor_with_interesting_pattern()
    spec = QuantizationSpec(dtype=Dtype.mx, ch_axis=axis, group_size=block_size, mx_element_dtype=element_dtype)
    observer = PerBlockMXObserver(qspec=spec)
    observer(x_orig)
    scale, _ = observer.calculate_qparams()
    fake_quantize_mx(x_orig, scale, element_dtype, axis, block_size)


@pytest.mark.parametrize("torch_dtype,qdtype,axis,block_size,expected_output", [
    (torch.float32, Dtype.mx6, -1, 16,
     torch.tensor([[[[10., 20., 32., 40.], [20., 40., 64., 80.], [32., 60., 88., 120.]],
                    [[112., 120., 128., 144.], [128., 144., 160., 176.], [128., 160., 192., 224.]]]])),
    (torch.float32, Dtype.mx9, -1, 16,
     torch.tensor([[[[10., 20., 30., 40.], [20., 40., 60., 80.], [30., 60., 90., 120.]],
                    [[110., 120., 130., 140.], [120., 140., 160., 180.], [130., 160., 190., 220.]]]])),
    (torch.float16, Dtype.mx6, -1, 16,
     torch.tensor([[[[10., 20., 32., 40.], [20., 40., 64., 80.], [32., 60., 88., 120.]],
                    [[112., 120., 128., 144.], [128., 144., 160., 176.], [128., 160., 192., 224.]]]],
                  dtype=torch.float16)),
    (torch.float16, Dtype.mx9, -1, 16,
     torch.tensor([[[[10., 20., 30., 40.], [20., 40., 60., 80.], [30., 60., 90., 120.]],
                    [[110., 120., 130., 140.], [120., 140., 160., 180.], [130., 160., 190., 220.]]]],
                  dtype=torch.float16)),
    (torch.bfloat16, Dtype.mx6, -1, 16,
     torch.tensor([[[[10., 20., 32., 40.], [20., 40., 64., 80.], [32., 60., 88., 120.]],
                    [[112., 120., 128., 144.], [128., 144., 160., 176.], [128., 160., 192., 224.]]]],
                  dtype=torch.bfloat16)),
    (torch.bfloat16, Dtype.mx9, -1, 16,
     torch.tensor([[[[10., 20., 30., 40.], [20., 40., 60., 80.], [30., 60., 90., 120.]],
                    [[110., 120., 130., 140.], [120., 140., 160., 180.], [130., 160., 190., 220.]]]],
                  dtype=torch.bfloat16)),
])
def test_per_block_to_fake_quantize_mx6_mx9(torch_dtype, qdtype, axis, block_size, expected_output):
    x_orig = create_4d_tensor_with_interesting_pattern().to(torch_dtype)
    spec = QuantizationSpec(dtype=qdtype,
                            ch_axis=axis,
                            observer_cls=PerBlockMXObserver,
                            is_dynamic=True,
                            qscheme=QSchemeType.per_group,
                            group_size=block_size,
                            round_method=RoundType.half_even)

    observer = PerBlockMXObserver(qspec=spec)
    observer(x_orig)
    scale, zero_point = observer.calculate_qparams()
    output_tensor = torch.ops.quark.fake_quantize(qdtype.value, x_orig, scale, zero_point, axis, block_size, 0.0, 0.0,
                                                  0, spec.qscheme.value, "")
    assert torch.all(torch.isclose(output_tensor, expected_output))


def generate_test_case_input_normal():
    normal_input = torch.tensor(
        [[-406., -881., 227., -676., 404., 291., 267., 286.], [-557., 505., -175., -252., -518., -136., -134., 990.],
         [-148., 413., -346., -954., 748., -877., -201., 338.], [-262., 437., 755., 756., 772., 767., 968., -989.],
         [336., -38., 601., -162., 585., -686., 610., 98.], [-718., 957., -854., -985., -570., 989., -774., 695.],
         [708., -71., 863., 260., -252., 558., -750., -849.], [-396., -986., -329., 814., -340., -291., 141., 784.]],
        dtype=torch.float32)
    return normal_input

def generate_test_case_input():
    test_data = {
        'normal':
        generate_test_case_input_normal(),
        'zeros':
        torch.tensor(
            [[0., 0., 0., 0., 0., 0., 0., 0.], [-557., 505., -175., -252., -518., -136., -134., 990.],
             [-148., 413., -346., -954., 748., -877., -201., 338.], [-262., 437., 755., 756., 772., 767., 968., -989.],
             [336., -38., 601., -162., 585., -686., 610., 98.], [-718., 957., -854., -985., -570., 989., -774., 695.],
             [708., -71., 863., 260., -252., 558., -750., -849.], [-396., -986., -329., 814., -340., -291., 141., 784.]
             ],
            dtype=torch.float32),
        'nan':
        torch.tensor(
            [[-406., torch.nan, 227., -676., 404., 291., 267., 286.],
             [-557., 505., -175., -252., -518., -136., -134., 990.],
             [-148., 413., -346., -954., 748., -877., -201., 338.], [-262., 437., 755., 756., 772., 767., 968., -989.],
             [336., -38., 601., -162., 585., -686., 610., 98.], [-718., 957., -854., -985., -570., 989., -774., 695.],
             [708., -71., 863., 260., -252., 558., -750., -849.], [-396., -986., -329., 814., -340., -291., 141., 784.]
             ],
            dtype=torch.float32),
        'inf':
        torch.tensor(
            [[-406., torch.inf, 227., -676., 404., 291., 267., 286.],
             [-557., 505., -175., -252., -518., -136., -134., 990.],
             [-148., 413., -346., -954., 748., -877., -201., 338.], [-262., 437., 755., 756., 772., 767., 968., -989.],
             [336., -38., 601., -162., 585., -686., 610., 98.], [-718., 957., -854., -985., -570., 989., -774., 695.],
             [708., -71., 863., 260., -252., 558., -750., -849.], [-396., -986., -329., 814., -340., -291., 141., 784.]
             ],
            dtype=torch.float32),
        'maximum':
        torch.tensor(
            [[-406., math.e**60, 227., -676., 404., 291., 267., 286.],
             [-557., 505., -175., -252., -518., -136., -134., 990.],
             [-148., 413., -346., -954., 748., -877., -201., 338.], [-262., 437., 755., 756., 772., 767., 968., -989.],
             [336., -38., 601., -162., 585., -686., 610., 98.], [-718., 957., -854., -985., -570., 989., -774., 695.],
             [708., -71., 863., 260., -252., 558., -750., -849.], [-396., -986., -329., 814., -340., -291., 141., 784.]
             ],
            dtype=torch.float32),
    }
    return test_data

def load_test_case_result():
    result = {
        'input': generate_test_case_input_normal(),
        'fp8_e4m3': {
            'torchao_result':
            torch.tensor(
                [[-416., -896., 224., -704., 416., 288., 256., 288.],
                 [-576., 512., -176., -256., -512., -128., -128., 896.],
                 [-144., 416., -352., -896., 768., -896., -208., 352.],
                 [-256., 448., 768., 768., 768., 768., 896., -896.], [320., -40., 576., -160., 576., -704., 640., 96.],
                 [-704., 896., -832., -896., -576., 896., -768., 704.],
                 [704., -72., 832., 256., -256., 576., -768., -832.],
                 [-384., -896., -320., 832., -352., -288., 144., 768.]],
                dtype=torch.float32),
            'MX_result':
            torch.tensor(
                [[-416., -896., 224., -704., 416., 288., 256., 288.],
                 [-576., 512., -176., -256., -512., -128., -128., 896.],
                 [-144., 416., -352., -896., 768., -896., -208., 352.],
                 [-256., 448., 768., 768., 768., 768., 896., -896.], [320., -40., 576., -160., 576., -704., 640., 96.],
                 [-704., 896., -832., -896., -576., 896., -768., 704.],
                 [704., -72., 832., 256., -256., 576., -768., -832.],
                 [-384., -896., -320., 832., -352., -288., 144., 768.]],
                dtype=torch.float32),
        },
        'fp8_e5m2': {
            'torchao_result':
            torch.tensor(
                [[-384., -896., 224., -640., 384., 320., 256., 256.],
                 [-512., 512., -160., -256., -512., -128., -128., 896.],
                 [-160., 384., -320., -896., 768., -896., -192., 320.],
                 [-256., 448., 768., 768., 768., 768., 896., -896.], [320., -40., 640., -160., 640., -640., 640., 96.],
                 [-768., 896., -896., -896., -512., 896., -768., 640.],
                 [768., -64., 896., 256., -256., 512., -768., -896.],
                 [-384., -896., -320., 768., -320., -320., 128., 768.]],
                dtype=torch.float32),
            'MX_result':
            torch.tensor(
                [[-384., -896., 224., -640., 384., 320., 256., 256.],
                 [-512., 512., -160., -256., -512., -128., -128., 896.],
                 [-160., 384., -320., -896., 768., -896., -192., 320.],
                 [-256., 448., 768., 768., 768., 768., 896., -896.], [320., -40., 640., -160., 640., -640., 640., 96.],
                 [-768., 896., -896., -896., -512., 896., -768., 640.],
                 [768., -64., 896., 256., -256., 512., -768., -896.],
                 [-384., -896., -320., 768., -320., -320., 128., 768.]],
                dtype=torch.float32),
        },
        'fp6_e3m2': {
            'torchao_result':
            torch.tensor(
                [[-384., -896., 224., -640., 384., 320., 256., 256.],
                 [-512., 512., -160., -256., -512., -128., -128., 896.],
                 [-160., 384., -320., -896., 768., -896., -192., 320.],
                 [-256., 448., 768., 768., 768., 768., 896., -896.], [320., -40., 640., -160., 640., -640., 640., 96.],
                 [-768., 896., -896., -896., -512., 896., -768., 640.],
                 [768., -64., 896., 256., -256., 512., -768., -896.],
                 [-384., -896., -320., 768., -320., -320., 128., 768.]],
                dtype=torch.float32),
            'MX_result':
            torch.tensor(
                [[-384., -896., 224., -640., 384., 320., 256., 256.],
                 [-512., 512., -160., -256., -512., -128., -128., 896.],
                 [-160., 384., -320., -896., 768., -896., -192., 320.],
                 [-256., 448., 768., 768., 768., 768., 896., -896.], [320., -40., 640., -160., 640., -640., 640., 96.],
                 [-768., 896., -896., -896., -512., 896., -768., 640.],
                 [768., -64., 896., 256., -256., 512., -768., -896.],
                 [-384., -896., -320., 768., -320., -320., 128., 768.]],
                dtype=torch.float32),
        },
        'fp6_e2m3': {
            'torchao_result':
            torch.tensor(
                [[-416., -896., 224., -704., 416., 288., 256., 288.],
                 [-576., 512., -176., -256., -512., -128., -128., 960.],
                 [-144., 416., -352., -960., 768., -896., -208., 352.],
                 [-256., 448., 768., 768., 768., 768., 960., -960.], [320., -32., 576., -160., 576., -704., 640., 96.],
                 [-704., 960., -832., -960., -576., 960., -768., 704.],
                 [704., -64., 832., 256., -256., 576., -768., -832.],
                 [-384., -960., -320., 832., -352., -288., 144., 768.]],
                dtype=torch.float32),
            'MX_result':
            torch.tensor(
                [[-416., -896., 224., -704., 416., 288., 256., 288.],
                 [-576., 512., -176., -256., -512., -128., -128., 960.],
                 [-144., 416., -352., -960., 768., -896., -208., 352.],
                 [-256., 448., 768., 768., 768., 768., 960., -960.], [320., -32., 576., -160., 576., -704., 640., 96.],
                 [-704., 960., -832., -960., -576., 960., -768., 704.],
                 [704., -64., 832., 256., -256., 576., -768., -832.],
                 [-384., -960., -320., 832., -352., -288., 144., 768.]],
                dtype=torch.float32),
        },
        'fp4': {
            'torchao_result':
            torch.tensor(
                [[-384., -768., 256., -768., 384., 256., 256., 256.],
                 [-512., 512., -192., -256., -512., -128., -128., 768.],
                 [-128., 384., -384., -768., 768., -768., -192., 384.],
                 [-256., 384., 768., 768., 768., 768., 768., -768.], [384., -64., 512., -192., 512., -768., 512., 128.],
                 [-768., 768., -768., -768., -512., 768., -768., 768.],
                 [768., -64., 768., 256., -256., 512., -768., -768.],
                 [-384., -768., -384., 768., -384., -256., 128., 768.]],
                dtype=torch.float32),
            'MX_result':
            torch.tensor(
                [[-384., -768., 256., -768., 384., 256., 256., 256.],
                 [-512., 512., -192., -256., -512., -128., -128., 768.],
                 [-128., 384., -384., -768., 768., -768., -192., 384.],
                 [-256., 384., 768., 768., 768., 768., 768., -768.], [384., -64., 512., -192., 512., -768., 512., 128.],
                 [-768., 768., -768., -768., -512., 768., -768., 768.],
                 [768., -64., 768., 256., -256., 512., -768., -768.],
                 [-384., -768., -384., 768., -384., -256., 128., 768.]],
                dtype=torch.float32),
        }
    }
    return result

quark_mx_dtype_lst = [Dtype.fp8_e4m3, Dtype.fp8_e5m2, Dtype.fp6_e3m2, Dtype.fp6_e2m3, Dtype.fp4, Dtype.int8]

@pytest.mark.parametrize("quark_mx_dtype", quark_mx_dtype_lst)
def test_fake_quantize_mx(quark_mx_dtype):
    test_data = generate_test_case_input()
    for scene, test_tensor in test_data.items():
        block_size = 32
        axis = 1
        mx_element_dtype = quark_mx_dtype
        _, _, emax = get_dtype_params(mx_element_dtype)

        block_x = reshape_to_blocks(test_tensor, block_size, axis)
        scale, _ = torch.max(torch.abs(block_x), dim=axis + 1, keepdim=True)
        scale = torch.pow(2, torch.floor(torch.log2(scale)) - emax)

        fake_quantize_mx(input_tensor=test_tensor.clone(),
                         scale=scale,
                         mx_element_dtype=mx_element_dtype,
                         axis=axis,
                         block_size=block_size)

quark_supported_elem_dtype = {
    "fp8_e4m3": Dtype.fp8_e4m3,
    "fp8_e5m2": Dtype.fp8_e5m2,
    "fp6_e3m2": Dtype.fp6_e3m2,
    "fp6_e2m3": Dtype.fp6_e2m3,
    "fp4": Dtype.fp4,
    "int8": Dtype.int8,
}
elem_dtype_lst = ["fp8_e4m3", "fp8_e5m2", "fp6_e3m2", "fp6_e2m3", "fp4"]

@pytest.mark.parametrize("elem_dtype", elem_dtype_lst)
def test_compare_quark_ao_mx_repo(elem_dtype):
    """
    compare the performance of quark, torchao, MX
    quark: 0.1.0+559df62f
    torchao: 0.3.1
    """
    result = load_test_case_result()
    test_tensor = result["input"]

    block_size, axis = 32, 1
    mx_element_dtype = quark_supported_elem_dtype[elem_dtype]
    _, _, emax = get_dtype_params(mx_element_dtype)
    block_x = reshape_to_blocks(test_tensor, block_size, axis)
    scale, _ = torch.max(torch.abs(block_x), dim=axis + 1, keepdim=True)
    scale = torch.pow(2, torch.floor(torch.log2(scale)) - emax)

    quark_output_tensor = fake_quantize_mx(input_tensor=test_tensor.clone(),
                                           scale=scale,
                                           mx_element_dtype=mx_element_dtype,
                                           axis=axis,
                                           block_size=block_size)
    torchao_result = result[elem_dtype]["torchao_result"]
    MX_result = result[elem_dtype]["MX_result"]

    max_diff_ao = torch.max(abs(quark_output_tensor - torchao_result))
    max_diff_MX = torch.max(abs(quark_output_tensor - MX_result))
    assert max_diff_ao == 0, f"The {elem_dtype} quantization result of quark and torchao is different"
    assert max_diff_MX == 0, f"The {elem_dtype} quantization result of quark and MX is different"
