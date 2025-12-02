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
    if inp is not None:
        if (
            "attention_mask" in filtered_kwargs
            and filtered_kwargs["attention_mask"] is not None
            and inp.shape != filtered_kwargs["attention_mask"].shape
        ):
            if inp.shape[0] > filtered_kwargs["attention_mask"].shape[0]:
                repeat_times = inp.shape[0] // filtered_kwargs["attention_mask"].shape[0]
                filtered_kwargs["attention_mask"] = filtered_kwargs["attention_mask"].repeat(
                    repeat_times, *[1] * (filtered_kwargs["attention_mask"].dim() - 1)
                )
            else:
                filtered_kwargs["attention_mask"] = filtered_kwargs["attention_mask"][0:1]
    return filtered_kwargs
