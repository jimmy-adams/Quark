#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import types
import torch.fx
from torch.fx import Node
from typing import Callable, Optional
from quark.torch.quantization.config.config import QuantizationConfig, Config
# Graph
from quark.torch.quantization.graph.optimization.replace_linear_to_qtlinear import replace_linear_qtlinear
from quark.torch.quantization.graph.optimization.replace_conv2d_to_qtconv2d import replace_conv2d_qtconv2d
from quark.torch.quantization.graph.optimization.replace_conv_bn_to_qt_model import replace_conv2dbn_quantizedconv_module
from quark.torch.quantization.graph.processor.insert_quantizer import insert_quantizer
from quark.torch.quantization.graph.processor.processor_utils import _convert_scalars_to_attrs
from quark.torch.quantization.graph.processor.processor_utils import OP_TO_ANNOTATOR
from quark.torch.quantization.graph.processor.processor_utils import propagate_annotation
from quark.torch.quantization.graph.torch_utils import allow_exported_model_train_eval
from quark.torch.quantization.nn.modules.quantize_conv_bn_fused import QuantizedConvBatchNorm2d
# from quark.torch.quantization.graph.optimization.remove_dropout_node import RemoveDropoutNode
from quark.torch.utils.log import DebugLogger, ScreenLogger
# from torch.ao.quantization.pt2e.utils import _get_node_name_to_scope
in_place_replace_ops = DebugLogger(name="in_place_replace_ops")
logger = ScreenLogger(__name__)

STATIC_OPS = [
    "quantized_convbn2d_act",  # include [QuantizedConvBatchNorm2d, QuantConv2d]
    "convlike_act",
    "add_act",
    'quantized_convbn2d_conv2d_linear',  # include [QuantLinear, QuantizedConvBatchNorm2d, QuantConv2d]
    "convlike",
    "adaptive_avg_pool2d",
    "avg_pool2d",
    "max_pool2d",
    "add",
    'mean',
    'sum',
    'hardtanh',
    'relu6',
]


def _quant_optimize(model: torch.fx.GraphModule) -> torch.fx.GraphModule:
    '''
        using QuantizedConvBatchNorm2d can let training process more stable and quantizer more easily,
        [ops.aten.conv2d -> ops.aten.cudnn_batch_norm] -> QuantizedConvBatchNorm2d
        '''
    # 1: [ops.aten.conv2d -> ops.aten.cudnn_batch_norm] -> QuantizedConvBatchNorm2d/QuantizedConv2d
    # TODO further refin 1.if CLE etc. con + bn -> qconv 2. IF NO FOLD: conv + vn -> QuantizedConvBatchNorm2d
    replace_conv2dbn_quantizedconv_module(model)
    # 2: [ops.aten.linear] -> QuantLinear
    replace_linear_qtlinear(model)
    # 3: [ops.aten.conv2d] -> QuantConv2d
    replace_conv2d_qtconv2d(model)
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
    model_device = [module for module in model.parameters()][0].device
    original_graph_meta = model.meta
    # node_name_to_scope = _get_node_name_to_scope(model)
    # optimize before annotation
    # TODO haoliang optimize check e.g(1. one param/tensor share over one time 2.)
    model = _quant_optimize(model)
    # TODO skip(transform_for_annotation), hard to handle network like VisionTransformer
    # model = transform_for_annotation(model)
    annotate(model, config)
    model.to(model_device)
    # inset the quantizer
    model = insert_quantizer(model)
    model.meta.update(original_graph_meta)
    model.freeze_model = types.MethodType(freeze_model, model)  # type: ignore [assignment]
    return allow_exported_model_train_eval(model)
