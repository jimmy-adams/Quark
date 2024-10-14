#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import types
import torch.fx
from torch.fx import Node
from typing import Callable, Optional, List, Dict
from quark.torch.quantization.config.config import QuantizationConfig, Config
# Graph
from quark.torch.quantization.graph.optimization.replace_linear_to_qtlinear import replace_linear_qtlinear
from quark.torch.quantization.graph.optimization.replace_conv2d_to_qtconv2d import replace_conv2d_qtconv2d
from quark.torch.quantization.graph.optimization.replace_conv_bn_to_qt_model import replace_conv2dbn_quantizedconv_module
from quark.torch.quantization.graph.optimization.replace_convtranspose2d_to_qtconvtranspose2d import replace_convtranspose2d_qtconvtranspose2d
from quark.torch.quantization.graph.processor.insert_quantizer import insert_quantizer
from quark.torch.quantization.graph.processor.processor_utils import _convert_scalars_to_attrs
from quark.torch.quantization.graph.processor.processor_utils import OP_TO_ANNOTATOR
from quark.torch.quantization.graph.processor.processor_utils import propagate_annotation
from quark.torch.quantization.graph.torch_utils import allow_exported_model_train_eval
from torch.ao.quantization.pt2e.utils import _get_tensor_constant_from_node
from quark.torch.quantization.graph.torch_utils import LINEAR_OPS, CONV1D_OPS, CONV2D_OPS, BATCHNORM_OPS
from quark.torch.quantization.nn.modules.quantize_conv_bn_fused import QuantizedConvBatchNorm2d
# from quark.torch.quantization.graph.optimization.remove_dropout_node import RemoveDropoutNode
from quark.shares.utils.log import DebugLogger, ScreenLogger
# from torch.ao.quantization.pt2e.utils import _get_node_name_to_scope
in_place_replace_ops = DebugLogger(name="in_place_replace_ops")
logger = ScreenLogger(__name__)

STATIC_OPS = [
    "quantized_convbn_act",  # include [QuantLinear, QuantizedConvBatchNorm2d, QuantConv2d, QuantConvTranspose2d]
    "convlike_act",
    "add_act",
    'quantized_convbn_wo_act',  # include [QuantLinear, QuantizedConvBatchNorm2d, QuantConv2d, QuantConvTranspose2d]
    "convlike",
    "adaptive_avg_pool2d",
    "avg_pool2d",
    "max_pool2d",
    "element_arithmetic",  # elementary arithmetic: addition(+), subtraction(-), multiplication(*), division(/).
    'mean',
    'sum',  # the sum of all elements in input tensor.
    'hardtanh',
    'relu6',
]


def _share_weight_check(model: torch.fx.GraphModule) -> List[str]:
    '''
    In some models, like coat_tiny(in TIMM), some components may used over one time.
    This causes the parsed graph to contain multi conv/linear/bn use shared weight/bias.
    This function will pick out the names of the operations that used shared weights/biases.
    '''
    skip_op_list = []
    # The parameters' names are always weight and bias, and are positioned in indexes 1 and 2.
    need_check_opeartion = LINEAR_OPS + CONV1D_OPS + CONV2D_OPS + BATCHNORM_OPS
    param_name_count: Dict[str, int] = {}
    node_param_list: Dict[str, List[str]] = {}
    for n in model.graph.nodes:
        if n.op != "call_function" or n.target not in need_check_opeartion:
            continue

        opeartion_node = n
        # using index 1 to fetch weight is effective for linear, conv2d, batch_norm
        weight_node = opeartion_node.args[1]
        # using index 2 to fetch bias is effective for linear, conv2d, batch_norm
        bias_node = opeartion_node.args[2] if len(opeartion_node.args) > 2 else None
        node_param_list[opeartion_node.name] = []
        if isinstance(weight_node, Node) and weight_node.op == "get_attr" and isinstance(
                _get_tensor_constant_from_node(weight_node, model),  # type: ignore [no-untyped-call]
                torch.nn.Parameter):
            weight_name = weight_node.target
            param_name_count[
                weight_name] = 1 if weight_name not in param_name_count else param_name_count[weight_name] + 1
            node_param_list[opeartion_node.name].append(weight_name)
        if bias_node is not None and isinstance(bias_node, Node) and bias_node.op == "get_attr" and isinstance(
                _get_tensor_constant_from_node(bias_node, model), torch.nn.Parameter):  # type: ignore [no-untyped-call]
            bias_name = bias_node.target
            param_name_count[bias_name] = 1 if bias_name not in param_name_count else param_name_count[bias_name] + 1
            node_param_list[opeartion_node.name].append(bias_name)

    for node_name, params_name_list in node_param_list.items():
        for param_name in params_name_list:
            if param_name_count[param_name] > 1:
                skip_op_list.append(node_name)
                break

    return skip_op_list


def _quant_optimize(model: torch.fx.GraphModule) -> torch.fx.GraphModule:
    '''
        using QuantizedConvBatchNorm2d can let training process more stable and quantizer more easily,
        [ops.aten.conv2d -> ops.aten.cudnn_batch_norm] -> QuantizedConvBatchNorm2d
        '''
    # because we replace [ops.aten.linear, ops.aten.conv2d, ops.aten.batch_norm] to quantizedModel
    # We need to pre-check to avoid share weights occasions.
    # 0: Check whether contain share weights occasion, if contain, we will skip replacement
    skip_op_name = _share_weight_check(model=model)
    if len(skip_op_name) > 0:
        logger.warning("In this model, total {} opeartions have shared parameters, skip model optimatition".format(
            len(skip_op_name)))
        return model

    # 1: [ops.aten.conv2d -> ops.aten.cudnn_batch_norm] -> QuantizedConvBatchNorm2d/QuantizedConv2d
    # TODO further refin 1.if CLE etc. con + bn -> qconv 2. IF NO FOLD: conv + vn -> QuantizedConvBatchNorm2d
    replace_conv2dbn_quantizedconv_module(model)
    # 2: [ops.aten.linear] -> QuantLinear
    replace_linear_qtlinear(model)
    # 3: [ops.aten.conv2d] -> QuantConv2d
    replace_conv2d_qtconv2d(model)
    # 4: [ops.aten.conv_transpose2d] -> QuantConvTranspose2d
    replace_convtranspose2d_qtconvtranspose2d(model)
    return model


def transform_for_annotation(model: torch.fx.GraphModule) -> torch.fx.GraphModule:
    '''Prepare before annotation, for both PTQ and QAT'''
    model = _convert_scalars_to_attrs(model)
    return model


def _annotate_all_static_patterns(
    model: torch.fx.GraphModule,
    quantization_config: Optional[QuantizationConfig],
    filter_fn: Optional[Callable[[Node], bool]] = None,
) -> torch.fx.GraphModule:
    if quantization_config is None:
        return model

    # TODO future annoate by configuration rather fixed order in STATIC_OPS
    for op in STATIC_OPS:
        OP_TO_ANNOTATOR[op](model, quantization_config, filter_fn)
    return model


def _annotate_for_static_quant_config(model: torch.fx.GraphModule, config: Config) -> torch.fx.GraphModule:
    # TODO haoliang refine [layer_type_quant_config]
    # layer_type_list = list(config.layer_type_quant_config.keys())
    # layer_name_list = list(config.layer_quant_config.keys())

    _annotate_all_static_patterns(model, config.global_quant_config, None)
    return model


def annotate(model: torch.fx.GraphModule, config: Config) -> torch.fx.GraphModule:
    model = _annotate_for_static_quant_config(model, config)
    propagate_annotation(model)
    return model


def freeze_model(model: torch.fx.GraphModule) -> torch.fx.GraphModule:
    '''
    After quantization, we need to export model (e.g onnx, torch.export),
    we regard the users will not need further calibration, training, optimization.
    '''
    # 1 if find QuantizedConvBatchNorm2d, then merge bn to conv, let the forward like a naive conv
    for module in model.modules():
        if isinstance(module, QuantizedConvBatchNorm2d):
            module.merge_bn_to_conv()
    # 2 if find dropout layer, delete them
    # model = RemoveDropoutNode().apply(model)
    logger.info('Freeze quantized torch.fx.GraphModule ')
    return model


def prepare_quant_model(model: torch.fx.GraphModule, config: Config) -> torch.fx.GraphModule:
    original_graph_meta = model.meta
    # node_name_to_scope = _get_node_name_to_scope(model)
    # optimize before annotation
    # TODO haoliang optimize check e.g(1. one param/tensor share over one time 2.)
    model = _quant_optimize(model)
    model = transform_for_annotation(model)
    annotate(model, config)
    # inset the quantizer
    model = insert_quantizer(model)
    model.meta.update(original_graph_meta)
    model.freeze_model = types.MethodType(freeze_model, model)  # type: ignore [assignment]
    return allow_exported_model_train_eval(model)
