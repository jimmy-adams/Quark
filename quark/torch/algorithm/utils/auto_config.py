#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import torch
import torch.nn as nn
import os
import re
import json
from operator import add, mul
from typing import Tuple, Dict, List, Any, cast

from quark.shares.utils.log import ScreenLogger
from quark.torch.quantization.config.config import Config, RotationConfig, SmoothQuantConfig, AWQConfig

logger = ScreenLogger(__name__)


def is_auto_config_needed(config: Config) -> Tuple[int, int, bool]:
    smooth_position = -1  # Position of smooth config in pre-optimization, -1 if not found. We cannot use bool here because pre-optizization is a list related to orders. If we want to do smooth then do rotation, it will be like smooth_position=0 and rotation_position=1
    rotation_position = -1  # Position of rotation config in pre-optimization, -1 if not found. We cannot use bool here because pre-optizization is a list related to orders. If we want to do smooth then do rotation, it will be like smooth_position=0 and rotation_position=1
    is_awq_needed = False  # Here we use bool because

    # Iterate over pre-quant optimization configs
    for i, pre_optimization in enumerate(config.pre_quant_opt_config):
        if isinstance(pre_optimization, RotationConfig) and len(pre_optimization.scaling_layers) == 0:
            rotation_position = i
        elif isinstance(pre_optimization, SmoothQuantConfig) and len(pre_optimization.scaling_layers) == 0:
            smooth_position = i

    # Check if AWQ configuration is needed
    if isinstance(config.algo_config, AWQConfig) and len(config.algo_config.scaling_layers) == 0:
        is_awq_needed = True

    return smooth_position, rotation_position, is_awq_needed


def add_auto_config(model: nn.Module, dummy_input: torch.Tensor, config: Config, smooth_position: int,
                    rotation_position: int, is_awq_needed: bool) -> Config:
    logger.info(
        "Lack of specific information of algorithm configuration, auto generating algorithms configuration. It may take several minutes..."
    )

    # Create EasyGraph instance for processing
    eg = EasyGraph(model, dummy_input, rotation_position=(rotation_position >= 0))

    # Generate rotation configuration if needed
    if rotation_position >= 0:
        logger.info("Auto generating rotation configuration...")
        rotation_config_dict = eg.get_rotation_config()
        config.pre_quant_opt_config[rotation_position] = cast(RotationConfig,
                                                              RotationConfig.from_dict(rotation_config_dict))
        # dump_config_to_json(model, "rotations_config", rotation_config_dict)

    # Generate smooth configuration if needed
    if smooth_position >= 0:
        logger.info("Auto generating smooth configuration...")
        smooth_config = eg.get_parameterized_pair_config()
        config.pre_quant_opt_config[smooth_position] = cast(SmoothQuantConfig,
                                                            SmoothQuantConfig.from_dict(smooth_config))
        # dump_config_to_json(model, "parameterized_pair_config", smooth_config)

    # Generate AWQ configuration if needed
    if is_awq_needed:
        logger.info("Auto generating AWQ configuration...")
        awq_config = eg.get_parameterized_pair_config()
        config.algo_config = AWQConfig.from_dict(awq_config)
        # dump_config_to_json(model, "parameterized_pair_config", awq_config)

    return config


def find_nearest_module_name(node: torch.fx.node.Node) -> str:
    module_info: str = ""
    if 'nn_module_stack' in node.meta.keys():
        name_info = [value for name, value in node.meta['nn_module_stack'].items()][-1][0]
        module_info = name_info.replace("L['self'].", "")
        module_info = re.sub(r'\[(\d+)\]\.', r'.\1.', module_info)
        module_info = re.sub(r'\[(\d+)\]', r'.\1', module_info)
    return module_info


def dump_config_to_json(model: nn.Module, file_name: str, data_dict: Dict[str, Any]) -> None:
    # TODO: Move this function to quark.torch.quantization.config
    model_config_result = "model_config_result" + model.__class__.__name__ + '/'
    if not os.path.exists(model_config_result):
        os.makedirs(model_config_result)
    with open(os.path.join(model_config_result, (file_name + ".json")), 'w', encoding='utf-8') as f:
        json.dump(data_dict, f, ensure_ascii=False, indent=4)


class EasyGraph():

    def __init__(self, model: torch.nn.Module, sample_input: torch.Tensor, rotation_position: bool = False) -> None:
        self.name_2_module = {}
        for name, module in model.named_modules():
            self.name_2_module[name] = module
        self.parameterized_pair_list: Dict[str, List[str]] = {}
        self.rotation_pattern_list: List[List[str]] = []
        self.rotation_position = rotation_position

        def custom_backend(gm: torch.fx.GraphModule, example_inputs: List[torch.Tensor]) -> Any:
            model_graph = "model_graph"
            if not os.path.exists(model_graph):
                os.makedirs(model_graph)
            # graph_str = gm.print_readable()
            # with open(os.path.join(model_graph, self.model.__class__.__name__ + ".txt"), 'w') as f:
            #     f.write(graph_str)
            self.gm = gm
            # ---------------------------------------------------------------------
            # make name convert by param memory address
            param_dict: Dict[int, str] = {}
            self.parameters_convert: Dict[str, str] = {}

            for name, module in model.named_modules():
                for param_name, param in module.named_parameters():
                    param_dict[id(param)] = name

            for name, module in self.gm.named_modules():
                for param_name, param in module.named_parameters():
                    self.parameters_convert[name.lower()] = param_dict[id(param)]
            # ---------------------------------------------------------------------
            self.find_nn_linear()
            return gm.forward

        torch._dynamo.reset()
        self.model = model
        torch.compile(model, backend=custom_backend)(sample_input, use_cache=False)

    def _is_weight_node(self, node: torch.fx.node.Node) -> bool:
        return "source_fn_stack" not in node.meta.keys() and node.op == 'get_attr'

    def get_module_name_by_node(self, node: torch.fx.node.Node) -> Any:
        if "source_fn_stack" in node.meta.keys():
            module_info = [x for x in node.meta['source_fn_stack']]
            node_name = module_info[-1][0]
            if node_name in self.parameters_convert.keys():
                return self.parameters_convert[node_name]
            elif (node_name.lower() + '.weight') in self.parameters_convert.keys():
                return self.parameters_convert[node_name + '.weight'][:-7]
            elif (node_name.lower() + '_weight') in self.parameters_convert.keys():
                return self.parameters_convert[node_name + '.weight'][:-7]
            else:
                return find_nearest_module_name(node)
        else:
            return find_nearest_module_name(node)

    def find_nn_linear(self) -> None:
        for node in self.gm.graph.nodes:
            if 'source_fn_stack' in node.meta.keys():
                module_info = [x for x in node.meta['source_fn_stack']]
                if module_info[-1][-1] is torch.nn.Linear:
                    args_name_list = node.args
                    module_name = self.get_module_name_by_node(node)
                    self.find_merge_pair(args_name_list[0], [module_name])

    def _add_pair_list(self, node: torch.fx.node.Node, prefix_model: List[str]) -> None:
        prefix_model = [*prefix_model]
        module_name = self.get_module_name_by_node(node)

        if self.rotation_position:
            if len(prefix_model) != 2:
                prefix_model.append(module_name)
                if len(node.args) == 0:
                    # const parameters
                    parent_node = [k for k in node.users.keys()][0]
                    for node_args in parent_node.args:
                        if isinstance(node_args, torch.fx.node.Node):
                            if node_args is not node:
                                return self.find_merge_pair(node_args, prefix_model)
                else:
                    if node.meta["source_fn_stack"][-1][-1] is not torch.nn.Linear:
                        if isinstance(node.args[0], torch.fx.node.Node):
                            return self.find_merge_pair(node.args[0], prefix_model)
            else:
                prefix_model.append(module_name)
                self.rotation_pattern_list.append(prefix_model)
        else:
            # TODO: Add AWQ/Smooth/AutoSmooth getting pair method here
            pass

    def find_merge_pair(self, node: torch.fx.node.Node, prefix_model: List[str]) -> None:
        node_has_const_parameters = [
            torch.nn.modules.linear.Linear, torch.nn.modules.normalization.LayerNorm, torch.nn.modules.sparse.Embedding
        ]
        node_has_double_input_tensor = [mul, add]
        node_has_double_input_tensor_only_left = [torch.matmul, torch.bmm]
        node_has_one_input_tensor = [
            "getitem", "expand", "reshape", "contiguous", "transpose", "view", "permute", "to", "chunk"
        ]

        if not isinstance(node, torch.fx.node.Node):
            # print("node may is not torch.fx.node.Node")
            return

        if node.op == "placeholder":
            return

        if self._is_weight_node(node):
            return self._add_pair_list(node, prefix_model)

        node_type = [x for x in node.meta["source_fn_stack"]][-1][-1]
        node_type_str = str(node_type).replace("torch.nn.modules", "").replace("torch", "")
        if any(keyword is node_type for keyword in node_has_const_parameters):
            return self._add_pair_list(node, prefix_model)
        elif any(keyword is node_type for keyword in node_has_double_input_tensor):
            # double input tensor
            self.find_merge_pair(node.args[0], prefix_model)
            self.find_merge_pair(node.args[1], prefix_model)
        elif any(keyword is node_type for keyword in node_has_double_input_tensor_only_left):
            # double input tensor
            self.find_merge_pair(node.args[1], prefix_model)
        elif any(keyword in node_type_str for keyword in node_has_one_input_tensor):
            # single input tensor
            self.find_merge_pair(node.args[0], prefix_model)
        # else:
        # print("except:", node.name, node_type)

    def get_parameterized_pair_config(self) -> dict[str, Any]:
        parameterized_pair_dict: dict[str, Any] = {}
        scaling_layers = []
        for k, v in self.parameterized_pair_list.items():
            scaling_layers.append({"prev_op": k, "layers": v})
        parameterized_pair_dict['scaling_layers'] = scaling_layers
        parameterized_pair_dict['name'] = 'awq'  # TODO: Add name in dict in post_process
        return parameterized_pair_dict

    def get_rotation_config(self) -> dict[str, list[dict[str, Any]]]:
        data_dict: Dict[Any, Any] = {}
        result = []
        for k in self.rotation_pattern_list:
            if (k[2], k[1]) not in data_dict.keys():
                data_dict[(k[2], k[1])] = [k[0]]
            else:
                data_dict[(k[2], k[1])].append(k[0])

        data_dict2: Dict[Any, Any] = {}

        for k, v in data_dict.items():
            v.sort()
            v = tuple(v)
            if (v, k[1]) not in data_dict2.keys():
                data_dict2[(v, k[1])] = [k[0]]
            else:
                data_dict2[(v, k[1])].append(k[0])

        for k, v in data_dict2.items():
            result.append({"prev_modules": v, "norm_module": k[1], "next_modules": k[0]})

        data_dict = {"scaling_layers": result}

        return data_dict
