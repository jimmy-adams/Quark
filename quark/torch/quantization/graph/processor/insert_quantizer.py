#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
from typing import Dict, Optional
from torch.fx import GraphModule, Node
from torch.ao.quantization.quantizer import EdgeOrNode
from torch.ao.quantization.fx.utils import get_new_attr_name_with_prefix
from quark.torch.quantization.config.config import QuantizationSpec
from quark.torch.quantization.tensor_quantize import FakeQuantize
from quark.torch.quantization.nn.modules.quantize_conv_bn_fused import QuantizedConvBatchNorm2d
from quark.torch.quantization.nn.modules.quantize_linear import QuantLinear
from quark.torch.quantization.nn.modules.quantize_conv import QuantConv2d
from torch.ao.quantization.pt2e.prepare import _get_edge_or_node_to_qspec, _get_edge_or_node_to_group_id
from quark.shares.utils.log import ScreenLogger

logger = ScreenLogger(__name__)


def _create_fq_from_qspec(quantization_spec: Optional[QuantizationSpec]) -> FakeQuantize:
    """ Create fake quantize objects based on quantization spec
    """
    assert quantization_spec is not None
    assert isinstance(quantization_spec, QuantizationSpec)
    return FakeQuantize(quantization_spec)


def _get_fq_map(edge_or_node_to_group_id: Dict[EdgeOrNode, int],
                edge_or_node_to_qspec: Dict[EdgeOrNode, QuantizationSpec]) -> Dict[EdgeOrNode, FakeQuantize]:
    obs_or_fq_map: Dict[EdgeOrNode, FakeQuantize] = {}
    group_id_to_obs_or_fq: Dict[int, FakeQuantize] = {}
    for edge_or_node, qspec in edge_or_node_to_qspec.items():
        group_id = edge_or_node_to_group_id[edge_or_node]
        if group_id not in group_id_to_obs_or_fq:
            group_id_to_obs_or_fq[group_id] = _create_fq_from_qspec(qspec)
        obs_or_fq_map[edge_or_node] = group_id_to_obs_or_fq[group_id]
    return obs_or_fq_map


def _insert_quantizer_for_quantized_module(model: GraphModule) -> None:
    model_device = [module for module in model.parameters()][0].device
    for node in model.graph.nodes:
        if node.op != "call_module":
            continue
        if not isinstance(getattr(model, node.name), (QuantLinear, QuantConv2d)):
            continue
        quantized_mod = getattr(model, node.name)

        assert node.meta["weight_quantizer_quant_config"] is not None
        assert node.meta["bias_quantizer_quant_config"] is not None
        weight_qt_cfg = node.meta["weight_quantizer_quant_config"]
        quantized_mod._weight_quantizer = _create_fq_from_qspec(weight_qt_cfg).to(model_device)

        bias_qt_cfg = node.meta["bias_quantizer_quant_config"]
        if quantized_mod.bias is not None:
            quantized_mod._bias_quantizer = _create_fq_from_qspec(bias_qt_cfg).to(model_device)
    return


def _insert_quantizedConvBatchNorm2d(model: GraphModule) -> None:
    model_device = [module for module in model.parameters()][0].device
    for node in model.graph.nodes:
        if node.op != "call_module":
            continue
        if not isinstance(getattr(model, node.name), QuantizedConvBatchNorm2d):
            continue
        convbn_2d = getattr(model, node.name)

        assert node.meta["weight_quantizer_quant_config"] is not None
        assert node.meta["bias_quantizer_quant_config"] is not None
        weight_qt_cfg = node.meta["weight_quantizer_quant_config"]
        convbn_2d._weight_quantizer = _create_fq_from_qspec(weight_qt_cfg).to(model_device)

        bias_qt_cfg = node.meta["bias_quantizer_quant_config"]
        if convbn_2d.bn.track_running_stats is True or convbn_2d.bias is not None:
            convbn_2d._bias_quantizer = _create_fq_from_qspec(bias_qt_cfg).to(model_device)
    return


def _instance_fkq_in_module(model: GraphModule) -> None:
    _insert_quantizedConvBatchNorm2d(model)
    _insert_quantizer_for_quantized_module(model)
    return


def _insert_obs_or_fq(
    node: Node,
    obs_or_fq: FakeQuantize,
    model: GraphModule,
) -> None:
    prefix = 'fake_quantizer_'
    get_new_obs_or_fq_name = get_new_attr_name_with_prefix(prefix)
    obs_or_fq_name = get_new_obs_or_fq_name(model)
    setattr(model, obs_or_fq_name, obs_or_fq)
    with model.graph.inserting_after(node):
        obs_or_fkq_node = model.graph.create_node('call_module', obs_or_fq_name, (node, ), {})

    orig_users = list(node.users.keys())
    for user_node in orig_users:
        if user_node is obs_or_fkq_node:
            continue
        user_node.replace_input_with(node, obs_or_fkq_node)


def _insert_obs_or_fkq(model: GraphModule, edge_or_node_to_group_id: Dict[EdgeOrNode, int],
                       obs_or_fq_map: Dict[EdgeOrNode, FakeQuantize]) -> None:
    '''
    Because at present, all operations have one output, so we can simplify the insert logic.
    '''
    model_device = [module for module in model.parameters()][0].device
    processed_obs_or_fkq_id = []
    for edge_or_node, group_id in edge_or_node_to_group_id.items():
        if group_id in processed_obs_or_fkq_id:
            continue
        processed_obs_or_fkq_id.append(group_id)
        # Skip insert quantizer if node's tensor device is not equal to model device
        if isinstance(edge_or_node, tuple):
            tensor_1_device = edge_or_node[0].meta['val'].device if isinstance(edge_or_node[0], Node) and hasattr(
                edge_or_node[0], "meta") and "val" in edge_or_node[0].meta else None
            tensor_2_device = edge_or_node[1].meta['val'].device if isinstance(edge_or_node[1], Node) and hasattr(
                edge_or_node[1], "meta") and "val" in edge_or_node[1].meta else None
            if tensor_1_device != tensor_2_device or tensor_1_device != model_device:
                logger.warning(
                    "During insert Quantizer, edge: {} contains multi/diff devices with model device: {}, skip insert".
                    format(edge_or_node, model_device))
                continue
        if isinstance(edge_or_node, Node):
            tensor_device = edge_or_node.meta['val'].device if hasattr(edge_or_node,
                                                                       "meta") and "val" in edge_or_node.meta else None
            if tensor_device != model_device:
                logger.warning(
                    "During insert Quantizer, Node: {} contains multi/diff devices with model device: {}, skip insert".
                    format(edge_or_node, model_device))
                continue

        fake_quant = obs_or_fq_map[edge_or_node].to(model_device)
        if isinstance(edge_or_node, Node):
            _insert_obs_or_fq(edge_or_node, fake_quant, model)
        else:
            _insert_obs_or_fq(edge_or_node[0], fake_quant, model)
    model.graph.eliminate_dead_code()
    model.recompile()
    return


def insert_quantizer(model: GraphModule, ) -> GraphModule:
    '''
    step 1 insert the Fakequantizer as node to graph
    '''
    edge_or_node_to_qspec = _get_edge_or_node_to_qspec(model)
    edge_or_node_to_group_id = _get_edge_or_node_to_group_id(edge_or_node_to_qspec)
    obs_or_fq_map = _get_fq_map(edge_or_node_to_group_id, edge_or_node_to_qspec)  # type: ignore [arg-type]

    _insert_obs_or_fkq(model, edge_or_node_to_group_id, obs_or_fq_map)
    model: GraphModule = GraphModule(model, model.graph)
    '''
    step 2 init the Fakequantizer in QuantizedConvBatchNorm2d (the fakequantizer will not treated as Node)
    '''
    _instance_fkq_in_module(model)
    return model
