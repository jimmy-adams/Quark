#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import sys
sys.path.append("..")
from quark.torch.quantization.graph.processor.processor import _quant_optimize
import torch
import torch.nn as nn
# from torch.fx import Node
from torch._export import capture_pre_autograd_graph
from quark.torch import ModelQuantizer
from quark.torch.quantization.tensor_quantize import ScaledFakeQuantize
from quark.torch.quantization.nn.modules.quantize_conv_bn_fused import QuantizedConvBatchNorm2d
from quark.torch.quantization.nn.modules.quantize_linear import QuantLinear
from quark.torch.quantization.nn.modules.quantize_conv import QuantConv2d, QuantConvTranspose2d
from quark.torch.quantization.config.config import QuantizationSpec, QuantizationConfig, Config
from quark.torch.quantization.config.type import Dtype, QSchemeType, ScaleType, RoundType, QuantizationMode
from quark.torch.quantization.observer.observer import PerTensorMinMaxObserver
from quark.shares.utils.testing_utils import torch_device
from quark.shares.utils.log import ScreenLogger
logger = ScreenLogger(__name__)

TEST_TOPIC = "torch FX graph mode quantization, align with hw deploy need\n"

INT8_PER_TENSER_SPEC = QuantizationSpec(dtype=Dtype.int8,
                                        qscheme=QSchemeType.per_tensor,
                                        observer_cls=PerTensorMinMaxObserver,
                                        symmetric=True,
                                        scale_type=ScaleType.float,
                                        round_method=RoundType.half_even,
                                        is_dynamic=False)
quant_config = QuantizationConfig(input_tensors=INT8_PER_TENSER_SPEC,
                                  output_tensors=INT8_PER_TENSER_SPEC,
                                  weight=INT8_PER_TENSER_SPEC,
                                  bias=INT8_PER_TENSER_SPEC)
quant_config = Config(global_quant_config=quant_config, quant_mode=QuantizationMode.fx_graph_mode)

'''
=============== Test if one module used over once ===============
in previous, if one module used over once, like the below example
(conv2d_1, conv2d_2, transposconv2d, linear_1)

Although, these modules will have one copy in torch module, in hardware (e.g IPU),
for better deployments, we will regard every convolutional operation in the forward path as a different conv, even though they share the same weight/bias.
'''
class TinyShareWeightModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv2d = nn.Conv2d(3, 32, 3, bias=True, padding=1)
        self.bn = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)

        # test forward twice
        self.conv2d_1 = nn.Conv2d(32, 32, 3, bias=True)
        self.bn_1 = nn.BatchNorm2d(32)
        self.relu_1 = nn.ReLU(inplace=True)
        # test forward twice
        self.conv2d_2 = nn.Conv2d(32, 32, 3, bias=True)
        # test forward twice
        self.transposconv2d = nn.ConvTranspose2d(32, 32, (3, 3), bias=True)
        # test forward twice
        self.linear_1 = nn.Linear(32, 32)

        self.adaptive_avg_pool2d = nn.AdaptiveAvgPool2d((1, 1))
        self.linear = nn.Linear(32, 10)

    def forward(self, x):
        x = self.bn(self.conv2d(x))  # quantizer: w, b, input -> 3
        x = self.relu(x)     # quantizer: outout -> 1
        # forward twice
        x = self.relu_1(self.bn_1(self.conv2d_1(x)))  # quantizer: w, b, output -> 3
        x = self.relu_1(self.bn_1(self.conv2d_1(x)))  # quantizer: w, b, output -> 3
        # forward twice
        x = self.conv2d_2(x)  # quantizer: w, b, output -> 3
        x = self.conv2d_2(x)  # quantizer: w, b, output -> 3
        # forward twice
        x = self.transposconv2d(x)  # quantizer: w, b, output -> 3
        x = self.transposconv2d(x)  # quantizer: w, b, output -> 3

        x = self.adaptive_avg_pool2d(x)
        x = torch.flatten(x, 1)  # quantizer: output -> 1
        # forward twice
        x = self.linear_1(x)  # quantizer: w, b, output -> 3
        x = self.linear_1(x)  # quantizer: w, b, output -> 3
        x = self.linear_1(x)  # quantizer: w, b, output -> 3
        x = self.linear_1(x)  # quantizer: w, b, output -> 3
        x = self.linear(x)   # quantizer: w, b, output -> 3
        return x

def test_torch_module_used_over_once_optim_strategy():
    '''
    test torch model that if one submodel that contain parameter used over once
    , test code will show how the fx graph model is optimized for better deployment.
    '''
    float_model = TinyShareWeightModel().to(torch_device).eval()
    example_inputs = (torch.rand(1, 3, 112, 112).to(torch_device), )
    # session 1
    # ========== test using hardware constrain ===============
    graph_model = capture_pre_autograd_graph(float_model, example_inputs)
    # TODO for torch version >= 2.5
    # graph_model = torch.export.export_for_training(float_model, example_inputs).module()
    optimized_fx_graph_before_qt = _quant_optimize(graph_model)
    out_fp32 = float_model.eval()(example_inputs[0])
    for module in graph_model.modules():
        if isinstance(module, QuantizedConvBatchNorm2d):
            module.freeze_bn_stats()
    out_opt_fx_graph = optimized_fx_graph_before_qt(example_inputs[0])
    count_QuantizedConvBatchNorm2d, count_QuantConv2d, count_QuantConvTranspose2d, count_QuantLinear = 0, 0, 0, 0
    for module in graph_model.modules():
        if isinstance(module, QuantizedConvBatchNorm2d):
            module.freeze_bn_stats()
            count_QuantizedConvBatchNorm2d += 1
        if isinstance(module, QuantConv2d):
            count_QuantConv2d += 1
        if isinstance(module, QuantConvTranspose2d):
            count_QuantConvTranspose2d += 1
        if isinstance(module, QuantLinear):
            count_QuantLinear += 1
    assert count_QuantizedConvBatchNorm2d == 3, "QuantizedConvBatchNorm2d should be 3"
    assert count_QuantConv2d == 2, "QuantConv2d should be 2"
    assert count_QuantConvTranspose2d == 2, "QuantConvTranspose2d should be 2"
    assert count_QuantLinear == 5, "QuantLinear should be 5"
    assert torch.allclose(out_fp32, out_opt_fx_graph)
    graph_model = capture_pre_autograd_graph(float_model, example_inputs)
    quantizer = ModelQuantizer(quant_config)
    quantized_model = quantizer.quantize_model(graph_model, [torch.rand(4, 3, 112, 112).to(torch_device) for _ in range(3)])
    count_quantizer = 0
    for module in quantized_model.modules():
        if isinstance(module, ScaledFakeQuantize):
            count_quantizer += 1
    assert count_quantizer == 38, "The total quantizer in this model should be 38"
    quantized_model(example_inputs[0])
    # session 2
    # ========== test using hardware constrain ===============
    graph_model = capture_pre_autograd_graph(float_model, example_inputs)
    optimized_fx_graph_before_qt = _quant_optimize(graph_model, hw_constrain=False)
    out_fp32 = float_model.eval()(example_inputs[0])
    for module in graph_model.modules():
        if isinstance(module, QuantizedConvBatchNorm2d):
            module.freeze_bn_stats()
    out_opt_fx_graph = optimized_fx_graph_before_qt(example_inputs[0])
    count_QuantizedConvBatchNorm2d, count_QuantConv2d, count_QuantConvTranspose2d, count_QuantLinear = 0, 0, 0, 0
    for module in graph_model.modules():
        if isinstance(module, QuantizedConvBatchNorm2d):
            module.freeze_bn_stats()
            count_QuantizedConvBatchNorm2d += 1
        if isinstance(module, QuantConv2d):
            count_QuantConv2d += 1
        if isinstance(module, QuantConvTranspose2d):
            count_QuantConvTranspose2d += 1
        if isinstance(module, QuantLinear):
            count_QuantLinear += 1
    assert count_QuantizedConvBatchNorm2d == 2, "QuantizedConvBatchNorm2d should be 2"
    assert count_QuantConv2d == 1, "QuantConv2d should be 1"
    assert count_QuantConvTranspose2d == 1, "QuantConvTranspose2d should be 1"
    assert count_QuantLinear == 2, "QuantLinear should be 2"
    assert torch.allclose(out_fp32, out_opt_fx_graph)
    logger.info(TEST_TOPIC + "split module that used over one to seperate module, Passed")
    torch.cuda.empty_cache()

if __name__ == "__main__":
    torch.cuda.empty_cache()
    test_torch_module_used_over_once_optim_strategy()
    torch.cuda.empty_cache()
