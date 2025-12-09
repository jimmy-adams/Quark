#
# Copyright (C) 2023 - 2025 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import inspect
from typing import Any

import torch
import torch.nn as nn


def get_filtered_kwargs(module: nn.Module, kwargs: dict[str, Any], inp: torch.Tensor | None = None) -> dict[str, Any]:
    forward_params = inspect.signature(module.forward).parameters
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in forward_params}
    return filtered_kwargs
