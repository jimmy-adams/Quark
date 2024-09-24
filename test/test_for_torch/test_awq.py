#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import torch
import torch.nn as nn

from quark.torch.algorithm.awq.scale import apply_scale

class SimpleNN(nn.Module):
    def __init__(self, input_size, output_size):
        super(SimpleNN, self).__init__()
        self.fc = nn.Linear(input_size, output_size)
        self.gelu = nn.GELU()

    def forward(self, x):
        x = self.gelu(x)
        x = self.fc(x)
        return x

def test_apply_scale_for_gelu_fc():
    model = SimpleNN(input_size=6, output_size=3)
    scale = torch.Tensor([0.8687, 1.0146, 0.8218, 0.8765, 0.8521, 0.9272])
    scales_list = [('gelu', ('fc',), scale)]
    weight_old = model.fc.weight.data
    weight_golden = weight_old * scale
    apply_scale(model, scales_list)
    assert torch.equal(model.fc.weight.data, weight_golden)
