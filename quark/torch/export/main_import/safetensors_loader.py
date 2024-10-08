#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from typing import Union, Optional, Dict, List, Any
import json
from pathlib import Path
import torch
from quark.shares.utils.log import ScreenLogger, log_errors

logger = ScreenLogger(__name__)

SAFE_WEIGHTS_NAME = "model.safetensors"
SAFE_WEIGHTS_INDEX_NAME = "model.safetensors.index.json"

AWQ_TENSORS_MAP = {
    "weight": "weight",
    "qweight": "qweight",
    "weight_scale": "scales",
    "weight_zero_point": "qzeros",
    "bias": "bias"
}

QUARK_TENSORS_MAP = {
    "weight": "weight",
    "qweight": "weight",
    "weight_scale": "weight_scale",
    "weight_zero_point": "weight_zero_point",
    "bias": "bias",
    "bias_scale": "bias_scale",
    "bias_zero_point": "bias_zero_point",
    "input_scale": "input_scale",
    "input_zero_point": "input_zero_point",
    "output_scale": "output_scale",
    "output_zero_point": "output_zero_point",
}


class SafetensorsLoader:

    @log_errors
    def __init__(self, pretrained_dir: Union[str, Path], quant_method: str) -> None:
        safetensors_dir = Path(pretrained_dir)
        safetensors_path = safetensors_dir / SAFE_WEIGHTS_NAME
        safetensors_index_path = safetensors_dir / SAFE_WEIGHTS_INDEX_NAME
        self._quant_method = quant_method
        self._is_shared = None
        self._state_dict: Dict[str, torch.Tensor] = {}
        self._ops_names: List[str] = []
        if safetensors_path.exists():
            self._is_shared = False
            self._state_dict = self.load_state_dict(str(safetensors_path))
            tensor_names = list(self._state_dict.keys())
            ops_names = ['.'.join(name.split('.')[:-1]) for name in tensor_names]
            self._ops_names = list(set(ops_names))
        elif safetensors_index_path.exists():
            self._is_shared = True
            with open(str(safetensors_index_path), "r") as file:
                safetensors_indices = json.load(file)
            safetensors_files = [value for key, value in safetensors_indices["weight_map"].items()]
            safetensors_files = list(set(safetensors_files))
            for filename in safetensors_files:
                filepath = safetensors_dir / filename
                self._state_dict.update(self.load_state_dict(str(filepath)))
                tensor_names = list(self._state_dict.keys())
                ops_names = ['.'.join(name.split('.')[:-1]) for name in tensor_names]
                self._ops_names = list(set(ops_names))
        else:
            raise FileNotFoundError("Safetensors file does not exist")

    @staticmethod
    def load_state_dict(checkpoint_file: str) -> Dict[str, Any]:
        from safetensors.torch import load_file as safe_load_file
        return safe_load_file(checkpoint_file)  # type: ignore

    def get_tensor(self, op_name: str, tensor_type: str = "qweight") -> Optional[torch.Tensor]:
        tensors_suffix_map = QUARK_TENSORS_MAP
        if self.quant_method == "awq":
            tensors_suffix_map = AWQ_TENSORS_MAP
        if tensor_type not in tensors_suffix_map.keys():
            return None
        tensor_suffix = tensors_suffix_map[tensor_type]
        tensor_name = op_name + '.' + tensor_suffix
        if tensor_name not in self.state_dict.keys():
            return None
        return self.state_dict[tensor_name]

    @property
    def quant_method(self) -> str:
        return self._quant_method

    @property
    def state_dict(self) -> Dict[str, torch.Tensor]:
        return self._state_dict

    @property
    def ops_name(self) -> List[str]:
        return self._ops_names
