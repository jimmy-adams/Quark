#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import pytest
import torch
import torch.nn as nn
from quark.torch.quantization.config.type import Dtype, QSchemeType
from quark.torch.quantization.observer.observer import PerBlockMXObserver
from quark.torch.quantization.config.config import Config, QuantizationSpec, QuantizationConfig

from quark.torch import ModelQuantizer
from torch.utils.data import Dataset, DataLoader
import quark.torch.kernel  # noqa
from torch import ops  # type: ignore[attr-defined]


class ToyModel(nn.Module):

    def __init__(self, in_features, out_features):
        super(ToyModel, self).__init__()
        self.fc = nn.Linear(in_features=in_features, out_features=out_features)

    def forward(self, x):
        x = self.fc(x)
        return x


input_tensor = torch.ones(1, 4096, 4096)


class MyDataset(Dataset):

    def __init__(self):
        return

    def __len__(self):
        return 2

    def __getitem__(self, index):
        return input_tensor


def is_power_of_two(tensor):
    log2_values = torch.log2(tensor)
    return torch.all(log2_values == log2_values.round())


@pytest.mark.parametrize("dtype,group_size,is_mx_scale_constraint", [
    (Dtype.fp4, 32, True),
    (Dtype.fp4, 32, False),
    (Dtype.fp4, 16, False),
    (Dtype.fp8_e4m3, 32, True),
    (Dtype.fp8_e4m3, 32, False),
    (Dtype.fp8_e4m3, 16, False),
    (Dtype.fp8_e5m2, 32, True),
    (Dtype.fp8_e5m2, 32, False),
    (Dtype.fp8_e5m2, 16, False),
])
def test_fp_per_group_weight_quantization_qparams(dtype, group_size, is_mx_scale_constraint):

    FP_WEIGHT_PER_GROUP_SPEC = QuantizationSpec(dtype=dtype,
                                                qscheme=QSchemeType.per_group,
                                                observer_cls=PerBlockMXObserver,
                                                ch_axis=-1,
                                                group_size=group_size,
                                                is_mx_scale_constraint=is_mx_scale_constraint,
                                                is_dynamic=False)
    FP_WEIGHT_PER_GROUP_CONFIG = QuantizationConfig(weight=FP_WEIGHT_PER_GROUP_SPEC)
    model = ToyModel(in_features=4096, out_features=4096)
    model.fc.weight = torch.nn.Parameter(torch.randn([4096, 4096]))
    model(input_tensor)
    dataset = MyDataset()
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
    quant_config = Config(global_quant_config=FP_WEIGHT_PER_GROUP_CONFIG)
    quantizer = ModelQuantizer(quant_config)
    quant_model = quantizer.quantize_model(model, dataloader)
    assert quant_model.fc._weight_quantizer.scale.shape[1] == int(model.fc.weight.shape[0] / group_size)
    if is_mx_scale_constraint:
        assert group_size == 32
        assert is_power_of_two(quant_model.fc._weight_quantizer.scale)


@pytest.mark.parametrize("dtype,group_size", [
    (Dtype.fp4, 32),
    (Dtype.fp8_e4m3, 32),
    (Dtype.fp4, 16),
    (Dtype.fp8_e4m3, 16),
])
def test_fp_per_group_scaled_fake_quantize(dtype, group_size):
    tensor_shape = (4096, 4096)
    x: torch.Tensor = torch.randn(tensor_shape, dtype=torch.float32)

    scale_shape = (4096, int(4096 / group_size), 1)
    scale = torch.ones(scale_shape, dtype=torch.float32)
    zero_point = torch.zeros_like(scale, dtype=torch.int32)
    ch_axis = -1
    round_mode = 0

    if dtype == Dtype.fp4:
        quant_min, quant_max = -6.0, 6.0
    elif dtype == Dtype.fp8_e4m3:
        quant_min, quant_max = -448.0, 448.0
    else:
        raise KeyError("Unsupported dtype.")

    qx = ops.quark.scaled_fake_quantize(dtype.value, x, scale, zero_point, ch_axis, group_size, quant_min, quant_max,
                                        round_mode, QSchemeType.per_group.value, 'None')

    assert x.shape == qx.shape
