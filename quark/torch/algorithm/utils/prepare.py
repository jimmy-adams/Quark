#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations
import torch
from typing import List, Tuple, Any, Dict, cast
import torch.nn as nn
from quark.torch.algorithm.utils.module import get_device, move_to_device
from quark.torch.algorithm.utils.utils import clear_memory
from transformers import PreTrainedModel
from quark.torch.algorithm.utils.module import get_nested_attr_from_module


def cache_model_inps(model: PreTrainedModel, modules: nn.ModuleList, samples: List[Dict[str, Any]],
                     embedding_layer_name_list: List[str],
                     device: torch.device) -> Tuple[nn.ModuleList, Dict[str, Any], List[torch.Tensor]]:

    inps: List[torch.Tensor] = []
    layer_kwargs: Dict[str, Any] = {}

    modules[0] = modules[0].to(device)
    move_embed(model, embedding_layer_name_list, device)

    # get input and kwargs to layer 0
    # with_kwargs is only supported in PyTorch 2.0
    # use this Catcher hack for now
    class Catcher(nn.Module):

        def __init__(self, module: nn.Module) -> None:
            super().__init__()
            self.module = module

        def forward(self, *args: torch.Tensor, **kwargs: Any) -> None:
            # assume first input to forward is hidden states
            if len(args) > 0:
                hidden_states = args[0]
                del args
            else:
                first_key = list(kwargs.keys())[0]
                hidden_states = kwargs.pop(first_key)

            inps.append(hidden_states)
            layer_kwargs.update(kwargs)
            raise ValueError  # early exit to break later inference

        # patch layer 0 to catch input and kwargs

    cur_layer_device = get_device(modules[0])
    modules[0] = Catcher(modules[0])
    for sample in samples:
        if isinstance(sample, torch.Tensor):
            try:
                model(sample)
            except ValueError:  # work with early exit
                pass
        else:
            for k, v in sample.items():
                if len(v.shape) == 1:
                    v = v.unsqueeze(0)
                sample[k] = move_to_device(v, cur_layer_device)
            try:
                model(**sample)
            except ValueError:  # work with early exit
                pass
    del samples
    modules[0] = modules[0].module  # restore
    # inps = inps[0]

    modules[0] = modules[0].cpu()
    move_embed(model, embedding_layer_name_list, torch.device("cpu"))

    clear_memory()

    if layer_kwargs.get("attention_mask") is not None:
        layer_kwargs["attention_mask"] = layer_kwargs["attention_mask"].to(device)

    return modules, layer_kwargs, inps


def move_embed(model: nn.Module, embedding_layer_name_list: List[str], device: torch.device) -> None:
    for embedding_layer_name in embedding_layer_name_list:
        embedding_layer = get_nested_attr_from_module(model, embedding_layer_name)
        embedding_layer = embedding_layer.to(device)


def get_layers_for_scaling(module: nn.Module, input_feat: Dict[str, Any], module_kwargs: Dict[str, Any],
                           scaling_layers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    layers: List[Dict[str, Any]] = []

    for layer in scaling_layers:

        if "condition" in layer:
            condition_result = eval(layer["condition"])
            if not condition_result:
                continue

        linear_layers = []
        for i in range(len(layer['layers'])):
            linear_layers.append(get_nested_attr_from_module(module, layer['layers'][i]))

        layer_dict = dict(
            prev_op=get_nested_attr_from_module(module, layer['prev_op']),
            layers=linear_layers,
            inp=input_feat[layer['inp']],
        )

        if layer['module2inspect'] is not None:
            layer_dict['module2inspect'] = get_nested_attr_from_module(module, layer['module2inspect'])
        if layer['has_kwargs'] is True:
            layer_dict['kwargs'] = module_kwargs

        layers.append(layer_dict)

    return layers


def get_model_layers(model: nn.Module, layers_name: str) -> nn.ModuleList:
    model_layer = get_nested_attr_from_module(model, layers_name)
    return cast(nn.ModuleList, model_layer)
