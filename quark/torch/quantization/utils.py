#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from typing import Optional, Dict, Any, Union, Tuple
import gc
import torch
from quark.torch.quantization.config.type import Dtype


def clear_memory(weight: Optional[torch.Tensor] = None) -> None:
    if weight is not None:
        del weight
    gc.collect()
    torch.cuda.empty_cache()


def validate_qmin_qmax(quant_min: int, quant_max: int) -> None:
    assert (quant_min < quant_max), "qmin must be less than qmax."


def calculate_qmin_qmax(dtype: Dtype) -> tuple[Union[int, float], Union[int, float]]:
    # Fallback onto default 8-bit qmin and qmax calculation if dynamic range is not used.
    if dtype == Dtype.int8:
        return -128, 127
    elif dtype == Dtype.int4:
        return -8, 7
    elif dtype == Dtype.uint4:
        return 0, 15
    elif dtype == Dtype.fp8_e4m3:
        return -448, 448
    elif dtype == Dtype.bfloat16:
        return torch.finfo(torch.bfloat16).min, torch.finfo(torch.bfloat16).max
    elif dtype == Dtype.float16:
        return torch.finfo(torch.float16).min, torch.finfo(torch.float16).max
    else:
        raise ValueError("The qmin and qmax of {dtype} are not defined")


def get_num_bits(dtype: Dtype) -> Optional[Union[int, Tuple[int, int]]]:
    if dtype in [Dtype.int4, Dtype.uint4]:
        return 4
    elif dtype == Dtype.int8:
        return 8
    elif dtype == Dtype.fp8_e4m3:
        return (4, 3)
    else:
        return None


def deep_compare(dict1: Dict[str, Any], dict2: Dict[str, Any]) -> bool:
    if type(dict1) != type(dict2):
        return False
    if isinstance(dict1, dict):
        if dict1.keys() != dict2.keys():
            return False
        return all(deep_compare(dict1[k], dict2[k]) for k in dict1)
    elif isinstance(dict1, list):
        return set(dict1) == set(dict2)
    else:
        return dict1 == dict2
