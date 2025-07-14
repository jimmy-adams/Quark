#
# Modifications copyright(c) 2024 Advanced Micro Devices,Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from typing import List, Optional, Union, Any, Type, Literal, Dict
import torch
import torch.nn as nn
from accelerate.utils import (OffloadedWeightsLoader, PrefixedDataset)
from accelerate.hooks import AlignDevicesHook


class OffloadParameter:

    def __init__(self, module_list: Union[nn.Module, List[nn.Module]]):
        if isinstance(module_list, nn.Module):
            self.module_list: List[nn.Module] = [module_list]
        else:
            self.module_list = module_list

    def __enter__(self) -> None:
        for module in self.module_list:
            for name, sub_module in module.named_modules():
                if hasattr(sub_module, "_hf_hook"):
                    sub_module._hf_hook.pre_forward(sub_module)

    def __exit__(self, exc_type: Optional[Type[BaseException]], exc_val: Optional[BaseException],
                 exc_tb: Optional[Any]) -> None:
        pass


def offload_to_weights_map(
    weights_map: Union[PrefixedDataset, Dict[str, torch.Tensor], OffloadedWeightsLoader],
    key: str,
    value: torch.Tensor,
    offload_device: Optional[Union[torch.device, Literal["disk"]]] = None,
) -> None:

    if offload_device == "disk":
        raise ValueError(f"Cannot offload to disk with type {type(weights_map)}")

    if isinstance(weights_map, PrefixedDataset):
        dataset = weights_map.dataset
        key = f"{weights_map.prefix}{key}"
        offload_to_weights_map(dataset, key, value, offload_device)

    elif isinstance(weights_map, OffloadedWeightsLoader):
        if key not in weights_map.all_keys:
            weights_map.all_keys.append(key)

        if len(weights_map.index) <= 0:
            offload_to_weights_map(weights_map.state_dict, key, value, offload_device)

    elif isinstance(weights_map, dict):
        if offload_device is None:
            if key in weights_map:
                offload_device = weights_map[key].device
            else:
                tens = next(iter(weights_map.values()), None)
                if tens is None:
                    raise ValueError("Cannot infer offload device from empty weights_map")
                offload_device = tens.device

        weights_map[key] = value.to(device=offload_device)

    else:
        raise NotImplementedError("Updating offload data not implemented for weights_map of type "
                                  f"{type(weights_map)}")


def update_offload_parameter(
    module: torch.nn.Module,
    name: str,
    data: torch.Tensor,
    offload_device: Optional[Union[torch.device, Literal["disk"]]] = None,
) -> None:
    param: torch.nn.Parameter = getattr(module, name)
    if param.device != torch.device("meta") and data is not param.data:
        param.data.copy_(data)

    if (hasattr(module, "_hf_hook") and isinstance(module._hf_hook, AlignDevicesHook) and module._hf_hook.offload):
        weights_map = module._hf_hook.weights_map
        offload_to_weights_map(weights_map, name, data, offload_device)
