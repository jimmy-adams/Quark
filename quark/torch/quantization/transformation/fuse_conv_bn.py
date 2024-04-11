#
# Copyright 2019 Xilinx Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import torch.nn as nn


def fuse_conv_bn_inplace(conv: nn.Module, bn: nn.Module) -> None:
    conv_weight = conv.weight
    conv_bias = conv.bias
    bn_weight = bn.weight
    bn_bias = bn.bias
    bn_mean = bn.running_mean
    bn_var = bn.running_var
    eps = bn.eps

    fused_conv_weight = conv_weight * (bn_weight / torch.sqrt(bn_var + eps)).view(-1, 1, 1, 1)
    if conv_bias is None:
        conv.bias = torch.nn.Parameter(bn_bias - bn_mean * (bn_weight / torch.sqrt(bn_var + eps)))
    else:
        conv.bias.data = (conv_bias - bn_mean) * (bn_weight / torch.sqrt(bn_var + eps)) + bn_bias

    conv.weight.data = fused_conv_weight

    conv.bias = torch.nn.Parameter(conv.bias.data)


if __name__ == "__main__":
    import copy
    from quark.torch.quantization.fx.nn_trace import NNModuleTracer
    from torchvision.models import resnet18
    from quark.torch.quantization.fx.pattern_match import find_pattern_matches_for_nn_module
    model = resnet18()
    float_model = copy.deepcopy(model)
    float_model.cuda()
    float_model.eval()
    model.eval()
    model.cuda()

    example_input = torch.randn(1, 3, 224, 224).cuda()
    tracer = NNModuleTracer()
    graph = tracer.trace(model, (example_input, ), {})
    matched_patterns = find_pattern_matches_for_nn_module(pattern=[torch.nn.Conv2d, torch.nn.BatchNorm2d],
                                                          graph=graph,
                                                          model=model)

    for conv_node, bn_node in matched_patterns:
        conv_module = model.get_submodule(conv_node.target)
        bn_module = model.get_submodule(bn_node.target)
        fuse_conv_bn_inplace(conv_module, bn_module)
        p_name = ".".join(bn_node.target.split(".")[:-1])
        bn_name = bn_node.target.split(".")[-1]
        p_bn = model.get_submodule(p_name)
        setattr(p_bn, bn_name, torch.nn.Identity())

    original_output = float_model(example_input)
    fused_output = model(example_input)
    print(model)
    print(f"original sum: {original_output.sum()}")
    print(f"fused sum: {fused_output.sum()}")
    output_diff = (original_output - fused_output).abs().mean()
    print("Output difference after fusion: ", output_diff.item())
