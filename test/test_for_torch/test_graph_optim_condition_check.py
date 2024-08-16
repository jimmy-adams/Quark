#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import sys
sys.path.append("..")

import torch
import torch.nn as nn
from quark.torch.quantization.graph.processor.processor import _quant_optimize
from torch.nn import functional as F
from torch._export import capture_pre_autograd_graph

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CondConv2d(nn.Module):
    """ Conditionally Parameterized Convolution
    """
    __constants__ = ['in_channels', 'out_channels', 'dynamic_padding']

    def __init__(self, in_channels, out_channels, kernel_size=3,
                 stride=1, padding=0, dilation=1, groups=1, bias=False, num_experts=4):
        super(CondConv2d, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (kernel_size, kernel_size)
        self.stride = (stride, stride)
        self.dynamic_padding = False
        self.padding = (padding, padding)
        self.dilation = (dilation, dilation)
        self.groups = groups
        self.num_experts = num_experts

        self.weight_shape = (self.out_channels, self.in_channels // self.groups) + self.kernel_size
        weight_num_param = 1
        for wd in self.weight_shape:
            weight_num_param *= wd
        self.weight = torch.nn.Parameter(torch.Tensor(self.num_experts, weight_num_param))

        if bias:
            self.bias_shape = (self.out_channels,)
            self.bias = torch.nn.Parameter(torch.Tensor(self.num_experts, self.out_channels))
        else:
            self.register_parameter('bias', None)

    def forward(self, x, routing_weights):
        B, C, H, W = x.shape
        weight = torch.matmul(routing_weights, self.weight)
        new_weight_shape = (B * self.out_channels, self.in_channels // self.groups) + self.kernel_size
        weight = weight.view(new_weight_shape)
        bias = None
        if self.bias is not None:
            bias = torch.matmul(routing_weights, self.bias)
            bias = bias.view(B * self.out_channels)
        # move batch elements with channels so each batch element can be efficiently convolved with separate kernel
        # reshape instead of view to work with channels_last input
        x = x.reshape(1, B * C, H, W)

        out = F.conv2d(
            x, weight, bias, stride=self.stride, padding=self.padding,
            dilation=self.dilation, groups=self.groups * B)
        out = out.permute([1, 0, 2, 3]).view(B, self.out_channels, out.shape[-2], out.shape[-1])
        return out


class TinyModel(nn.Module):
    '''
    This model is particually designed to test graph optimization func,
    '''

    def __init__(self):
        super().__init__()
        self.conv2d = nn.Conv2d(3, 32, 3, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.routing_fn = nn.Linear(32, 4)
        self.conv2d_1 = CondConv2d(32, 64, 3, bias=False)
        self.relu_1 = nn.ReLU(inplace=True)
        self.adaptive_avg_pool2d = nn.AdaptiveAvgPool2d((1, 1))
        self.linear = nn.Linear(64, 10)

    def forward(self, x):
        x = self.conv2d(x)
        x = self.relu(x)
        pooled_inputs = F.adaptive_avg_pool2d(x, 1).flatten(1)  # CondConv routing
        routing_weights = torch.sigmoid(self.routing_fn(pooled_inputs))
        x = self.conv2d_1(x, routing_weights)
        x = self.relu_1(x)
        x = self.adaptive_avg_pool2d(x)
        x = torch.flatten(x, 1)
        x = x + 1
        x = self.linear(x)
        return x

# NOTE: in this model conv2d_1's weight is not a ordinary node that save a single Parameters
# in this case we do not perform torch.ops.aten.conv2d -> QuantConv2d
'''
sigmoid = torch.ops.aten.sigmoid.default(linear)
_param_constant3 = self._param_constant3
matmul = torch.ops.aten.matmul.default(sigmoid, _param_constant3)
view = torch.ops.aten.view.default(matmul, [64, 32, 3, 3])
reshape = torch.ops.aten.reshape.default(relu_, [1, 32, 54, 54])
conv2d_1 = torch.ops.aten.conv2d.default(reshape, view)
'''


def test_graph_replace_condition():
    float_model = TinyModel().to(device).eval()
    example_inputs = (torch.rand(1, 3, 56, 56).to(device), )
    # prepare the torch.fx.GraphModule
    graph_model = capture_pre_autograd_graph(float_model, example_inputs)
    _quant_optimize(graph_model)
    print("Finish test: test_graph_replace_condition")
