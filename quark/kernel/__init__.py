#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# type: ignore

import os
import torch
from torch.library import Library, impl
from types import ModuleType
from typing import Any, List, Optional
from .hw_emulation.hw_emulation_interface import quant_fp8_e4m3 as _quant_fp8_e4m3, dequant_fp8_e4m3 as _dequant_fp8_e4m3, quant_dequant_fp8_e4m3 as _quant_dequant_fp8_e4m3, fake_quantize_per_tensor_affine as _fake_quantize_per_tensor_affine


class RoundMode():
    FLOOR = 2
    ROUND = 3
    NEARBYINT = 8


# namespace
quant_scope_lib = Library("quant_scope", "DEF")

#
quant_scope_lib.define("quant_fp8_e4m3(Tensor x) -> Tensor")


@impl(quant_scope_lib, "quant_fp8_e4m3", "CompositeExplicitAutograd")
def quant_fp8_e4m3(x: torch.Tensor) -> Any:
    return _quant_fp8_e4m3(x)


quant_scope_lib.define("dequant_fp8_e4m3(Tensor x) -> Tensor")


@impl(quant_scope_lib, "dequant_fp8_e4m3", "CompositeExplicitAutograd")
def dequant_fp8_e4m3(x: torch.Tensor) -> Any:
    return _dequant_fp8_e4m3(x)


quant_scope_lib.define("quant_dequant_fp8_e4m3(Tensor x) -> Tensor")


@impl(quant_scope_lib, "quant_dequant_fp8_e4m3", "CompositeExplicitAutograd")
def quant_dequant_fp8_e4m3(x: torch.Tensor) -> Any:
    return _quant_dequant_fp8_e4m3(x)


quant_scope_lib.define("quant_fp8_e4m3_with_max(Tensor x, float max_value) -> Tensor")


@impl(quant_scope_lib, "quant_fp8_e4m3_with_max", "CompositeExplicitAutograd")
def quant_fp8_e4m3_with_max(x: torch.Tensor, max_value: float) -> Any:
    return _quant_fp8_e4m3(x, max_value)


quant_scope_lib.define("dequant_fp8_e4m3_with_max(Tensor x, float max_value) -> Tensor")


@impl(quant_scope_lib, "dequant_fp8_e4m3_with_max", "CompositeExplicitAutograd")
def dequant_fp8_e4m3_with_max(x: torch.Tensor, max_value: float) -> Any:
    return _dequant_fp8_e4m3(x, max_value)


quant_scope_lib.define("quant_dequant_fp8_e4m3_with_max(Tensor x, float max_value) -> Tensor")


@impl(quant_scope_lib, "quant_dequant_fp8_e4m3_with_max", "CompositeExplicitAutograd")
def quant_dequant_fp8_e4m3_with_max(x: torch.Tensor, max_value: float) -> Any:
    return _quant_dequant_fp8_e4m3(x, max_value)


quant_scope_lib.define(
    "fake_quantize_per_tensor_affine(Tensor inputs, Tensor scale, Tensor zero_point, int quant_min, int quant_max, int round_mode) -> Tensor"
)


@impl(quant_scope_lib, "fake_quantize_per_tensor_affine", "CompositeExplicitAutograd")
def fake_quantize_per_tensor_affine(inputs: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor, quant_min: int,
                                    quant_max: int, round_mode: int) -> Any:
    return _fake_quantize_per_tensor_affine(inputs, scale, zero_point, quant_min, quant_max, round_mode)
