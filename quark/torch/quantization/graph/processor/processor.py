#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import types
import torch.fx
from torch.fx import Node
from typing import Callable, Optional, Union
from quark.torch.quantization.config.config import QuantizationConfig, Config
# Graph
from quark.torch.quantization.nn.modules import quantize_conv_bn_fused
from quark.torch.quantization import tensor_quantize
from quark.torch.quantization.graph.optimization.replace_linear_to_qtlinear import replace_linear_qtlinear
from quark.torch.quantization.graph.optimization.replace_conv2d_to_qtconv2d import replace_conv2d_qtconv2d
from quark.torch.quantization.graph.optimization.replace_conv_bn_to_qt_model import replace_conv2dbn_quantizedconv_module
from quark.torch.quantization.graph.processor.insert_quantizer import insert_quantizer
from quark.torch.quantization.graph.processor.processor_utils import _convert_scalars_to_attrs
from quark.torch.quantization.graph.processor.processor_utils import OP_TO_ANNOTATOR
from quark.torch.quantization.graph.processor.processor_utils import propagate_annotation
from quark.torch.quantization.graph.torch_utils import allow_exported_model_train_eval
from quark.torch.utils.log import DebugLogger, ScreenLogger
# from torch.ao.quantization.pt2e.utils import _get_node_name_to_scope
in_place_replace_ops = DebugLogger(name="in_place_replace_ops")
logger = ScreenLogger(__name__)


def _update_bn_stats(model: Union[torch.nn.Module, torch.fx.GraphModule]) -> None:
    model.apply(quantize_conv_bn_fused.update_bn_stats)
    logger.info("Enable update bn_stats.")


def _freeze_bn_stats(model: Union[torch.nn.Module, torch.fx.GraphModule]) -> None:
    model.apply(quantize_conv_bn_fused.freeze_bn_stats)
    logger.info('Freeze bn_stats.')


def _enable_observer_model(model: Union[torch.nn.Module, torch.fx.GraphModule]) -> None:
    model.apply(tensor_quantize.enable_observer_model)
    logger.info('Enable observer.')


def _disable_observer_model(model: Union[torch.nn.Module, torch.fx.GraphModule]) -> None:
    model.apply(tensor_quantize.disable_observer_model)
    logger.info('Disable observer.')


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
    # TODO refine in next QAT update
    replace_conv2dbn_quantizedconv_module(model, ptq=True)  # PTQ (QuantizedConv2d) QAT(QuantizedConvBatchNorm2d)
    # 2: [ops.aten.linear] -> QuantLinear
    replace_linear_qtlinear(model)
    # 3: [ops.aten.conv2d] -> QuantConv2d
    replace_conv2d_qtconv2d(model)
    return model


def transform_for_annotation(model: torch.fx.GraphModule) -> torch.fx.GraphModule:
    '''Prepare before annotation, for both PTQ and QAT'''
    _convert_scalars_to_attrs(model)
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


def _update_model_function(model: torch.fx.GraphModule) -> torch.fx.GraphModule:
    model.update_bn_stats = types.MethodType(_update_bn_stats, model)  # type: ignore [assignment]
    model.freeze_bn_stats = types.MethodType(_freeze_bn_stats, model)  # type: ignore [assignment]
    model.enable_observer_model = types.MethodType(_enable_observer_model, model)  # type: ignore [assignment]
    model.disable_observer_model = types.MethodType(_disable_observer_model, model)  # type: ignore [assignment]
    return model


def prepare_quant_model(model: torch.fx.GraphModule, config: Config) -> torch.fx.GraphModule:
    model_device = [module for module in model.parameters()][0].device
    original_graph_meta = model.meta
    # node_name_to_scope = _get_node_name_to_scope(model)
    # optimize before annotation
    model = _quant_optimize(model)
    transform_for_annotation(model)
    annotate(model, config)
    model.to(model_device)
    # inset the quantizer
    model = insert_quantizer(model)
    model.meta.update(original_graph_meta)
    _update_model_function(model)
    return allow_exported_model_train_eval(model)
