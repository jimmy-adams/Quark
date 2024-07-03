#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import torch
from torch import ops  # type: ignore[attr-defined]
from torch.fx import GraphModule
from torch.nn.utils.fusion import fuse_conv_bn_weights
from quark.torch.quantization.graph.torch_utils import is_conv2d_node
from quark.torch.quantization.graph.optimization.utils import get_param_and_del_attr
from quark.torch.quantization.graph.optimization.utils import replace_ops_module_name_suffix
from quark.torch.quantization.nn.modules.quantize_conv import QuantConv2d
from quark.torch.quantization.nn.modules.quantize_conv_bn_fused import QuantizedConvBatchNorm2d
from quark.torch.quantization.config.config import QuantizationConfig
from quark.torch.utils.log import ScreenLogger

logger = ScreenLogger(__name__)


def replace_conv2dbn_quantizedconv_module(m: GraphModule, ptq: bool = True) -> None:
    '''
    replace [ops.aten.conv2d -> ops.aten.cudnn_batch_norm] to QuantConv2d(PTQ)/QuantizedConvBatchNorm2d(QAT)
    ops.aten.conv2d:
        args: (Tensor input, Tensor weight, Tensor? bias=None, int[2] stride=1, int[2] padding=0, int[2] dilation=1, int groups=1)
        required: [input, weight]
        optional: [bias=None, stride=[1,1], padding=[0,0], dilation=[1,1], groups=1]
    cudnn_batch_norm:
        args: (Tensor input, Tensor weight, Tensor? bias, Tensor? running_mean, Tensor? running_var, bool training, float exponential_average_factor, float epsilon) -> (Tensor, Tensor, Tensor, Tensor)
        required: [input, weight]
        optional: [bias, running_mean, running_var, training]
    '''
    batch_norm_ops = (ops.aten.batch_norm.default, ops.aten.cudnn_batch_norm.default,
                      ops.aten.native_batch_norm.default, ops.aten._native_batch_norm_legit.default,
                      ops.aten.miopen_batch_norm.default)
    count_replace_num = 0  # used for track
    for n in m.graph.nodes:
        if n.op != "call_function" or n.target not in batch_norm_ops:
            continue
        bn_node = n
        maybe_conv_node = bn_node.args[0]
        if not is_conv2d_node(maybe_conv_node):
            continue
        conv_node = maybe_conv_node

        # get param
        conv_weight_node = conv_node.args[1]
        conv_bias_node = conv_node.args[2] if len(conv_node.args) > 2 else None

        need_to_delete_node = [bn_node, conv_node, conv_weight_node]  # need to care order
        if conv_bias_node is not None:
            need_to_delete_node.append(conv_bias_node)

        bn_w_node = bn_node.args[1]
        bn_b_node = bn_node.args[2]
        bn_rm_node = bn_node.args[3]
        bn_rv_node = bn_node.args[4]
        need_to_delete_node += [bn_w_node, bn_b_node, bn_rm_node, bn_rv_node]

        # conv and bn param
        conv_weight = get_param_and_del_attr(m, conv_weight_node)
        conv_bias = get_param_and_del_attr(m, conv_bias_node) if conv_bias_node else None
        assert conv_weight is not None

        # init QuantConv2d/QuantizedConvBatchNorm2d
        # weight shape: out_channel, in_channel/group, kernel_size_0, kernel_size_1
        # conv_node.target._schema.arguments: ['input', 'weight', 'bias', 'stride', 'padding', 'dilation', 'groups']

        conv_groups = conv_node.args[6] if len(
            conv_node.args) >= 7 else conv_node.target._schema.arguments[6].default_value
        conv_out_channels = conv_weight.shape[0]
        conv_in_channels = conv_weight.shape[1] * conv_groups
        conv_kernel_size = conv_weight.shape[2]
        conv_stride = conv_node.args[3] if len(
            conv_node.args) >= 4 else conv_node.target._schema.arguments[3].default_value
        conv_padding = conv_node.args[4] if len(
            conv_node.args) >= 5 else conv_node.target._schema.arguments[4].default_value
        conv_dilation = conv_node.args[5] if len(
            conv_node.args) >= 6 else conv_node.target._schema.arguments[5].default_value

        conv_padding_mode = 'zeros'  # NOTE can not get from graph

        bn_w = get_param_and_del_attr(m, bn_w_node)
        bn_b = get_param_and_del_attr(m, bn_b_node)
        bn_run_m = get_param_and_del_attr(m, bn_rm_node)
        bn_run_v = get_param_and_del_attr(m, bn_rv_node)

        bn_training = bn_node.args[5]  # not used
        bn_momentum = bn_node.args[6]
        bn_eps = bn_node.args[7]

        if ptq is True:
            conv_module = QuantConv2d(
                conv_in_channels,
                conv_out_channels,
                conv_kernel_size,
                conv_stride,
                conv_padding,
                conv_dilation,
                0,
                conv_groups,
                True,  # if bn's running mean is not None, must fold to conv's bias
                conv_padding_mode,
                QuantizationConfig())  # init a empty qconfig
            fused_weight, fused_bias = fuse_conv_bn_weights(conv_weight,
                                                            conv_bias,
                                                            bn_run_m,
                                                            bn_run_v,
                                                            bn_eps,
                                                            bn_w,
                                                            bn_b,
                                                            transpose=False)
            conv_module.weight = fused_weight
            conv_module.bias = fused_bias
        else:
            conv_module = QuantizedConvBatchNorm2d(
                conv_in_channels,
                conv_out_channels,
                conv_kernel_size,
                conv_stride,
                conv_padding,
                conv_dilation,
                conv_groups,
                conv_bias_node is not None,  # if bn's running mean is not None, must fold to conv's bias
                conv_padding_mode,
                bn_eps,
                bn_momentum,
                False,
                QuantizationConfig())  # type: ignore[assignment]
            conv_module.weight = conv_weight
            conv_module.bias = conv_bias
            conv_module.bn.weight = bn_w
            conv_module.bn.bias = bn_b
            conv_module.bn.running_mean = bn_run_m
            conv_module.bn.running_var = bn_run_v
            conv_module.bn.num_batches_tracked = torch.tensor(
                0, device=conv_weight.device) if conv_weight is not None else torch.tensor(0)
            conv_module.bn.eps = bn_node.args[7]

        input_activation_node = conv_node.args[0]
        convbn_name = conv_node.name + replace_ops_module_name_suffix[type(conv_module)]
        setattr(m, convbn_name, conv_module)
        with m.graph.inserting_after(input_activation_node):
            convbn_node = m.graph.create_node('call_module', convbn_name, (input_activation_node, ), {})
            convbn_node.meta["val"] = conv_node.meta["val"]
            bn_node.next.replace_all_uses_with(convbn_node)
            for next_node in bn_node.users:
                need_to_delete_node.insert(0, next_node)
        [m.graph.erase_node(node) for node in need_to_delete_node]
        count_replace_num += 1
    logger.info("Totally replace op.conv2d->op.bn to {} count:\t{}".format(conv_module.__class__.__name__,
                                                                           count_replace_num))
    m.graph.eliminate_dead_code()
    m.recompile()
    return
