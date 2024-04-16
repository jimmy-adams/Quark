#
# Copyright 2019 Xilinx Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations
from typing import Tuple, TYPE_CHECKING
from abc import ABC, abstractmethod
import torch.nn as nn
import torch
if TYPE_CHECKING:
    from quark.torch.quantization.config.config import QuantizationSpec
from quark.torch.quantization.config.type import Dtype
from quark.torch.quantization.nn.utils import check_min_max_valid
from quark.torch.quantization.utils import calculate_qmin_qmax


class ObserverBase(ABC, nn.Module):

    def __init__(self, qspec: QuantizationSpec) -> None:
        super().__init__()
        self.dtype = qspec.dtype

    @abstractmethod
    def forward(self, x: torch.Tensor) -> None:
        pass


class PlaceholderObserver(ObserverBase):
    r"""
    Observer only passes its configuration to the quantized module's ``.from_float()``.

    Does not have any calculation.

    Only can be used for quantization to float16 and bfloat16 which doesn't require determining
    ranges.
    """

    def __init__(
        self,
        qspec: QuantizationSpec,
    ) -> None:
        super().__init__(qspec)

        self.dtype = qspec.dtype
        assert self.dtype in [Dtype.bfloat16, Dtype.float16
                              ], "PlaceholderObserver can only be used for bfloat16 and float16 quantization"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def extra_repr(self) -> str:
        return f"dtype={self.dtype}"


class UniformScalingObserver(ObserverBase):
    """
    Observer for uniform scaling quantizer. For example 'int uniform quantizer' or 'fp8 uniform scaling'.

    """

    eps: torch.Tensor

    def __init__(self, qspec: QuantizationSpec, eps: float = torch.finfo(torch.float32).eps) -> None:
        super().__init__(qspec)

        self.dtype = qspec.dtype
        self.register_buffer("eps", torch.tensor([eps]).to(torch.float16))

    def _calculate_qparams(self) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""Calculates the quantization parameters."""
        return self.calculate_qparams(self.min_val, self.max_val)

    def calculate_qparams(self, min_val: torch.Tensor, max_val: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""Calculates the quantization parameters."""
        if self.dtype in [Dtype.fp8_e4m3]:
            return self.calculate_fp8_quant_parameters(min_val, max_val)
        else:
            return self.calculate_int_quant_params(min_val, max_val)

    def calculate_int_quant_params(self, min_val: torch.Tensor,
                                   max_val: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:

        # TODO setup eps device when init
        self.eps = self.eps.to(min_val.device)

        if not check_min_max_valid(min_val, max_val):
            return torch.tensor([1.0], device=min_val.device.type), torch.tensor([0], device=min_val.device.type)

        quant_min, quant_max = self.quant_min, self.quant_max
        min_val_neg = torch.min(min_val, torch.zeros_like(min_val))
        max_val_pos = torch.max(max_val, torch.zeros_like(max_val))

        device = min_val_neg.device
        scale = torch.ones(min_val_neg.size(), dtype=torch.float32, device=device)
        zero_point = torch.zeros(min_val_neg.size(), dtype=torch.int32, device=device)

        if self.symmetric:
            max_val_pos = torch.max(-min_val_neg, max_val_pos)
            scale = max_val_pos / (float(quant_max - quant_min) / 2)
            scale = torch.max(scale, self.eps)
        else:
            # AWQ
            scale = (max_val_pos - min_val_neg) / float(quant_max - quant_min)
            # TODO: reset eps's device
            self.eps = self.eps.to(scale.device)
            scale = torch.max(scale, self.eps)
            zero_point = quant_min - torch.round(min_val_neg / scale).to(torch.int)
            zero_point = torch.clamp(zero_point, quant_min, quant_max)

        return scale, zero_point

    def calculate_fp8_quant_parameters(self, min_val: torch.Tensor,
                                       max_val: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        min_val_neg = torch.min(min_val, torch.zeros_like(min_val))
        max_val_pos = torch.max(max_val, torch.zeros_like(max_val))

        device = min_val_neg.device
        scale = torch.ones(min_val_neg.size(), dtype=torch.float32, device=device)
        zero_point = torch.zeros(min_val_neg.size(), dtype=torch.int32, device=device)

        amax = torch.maximum(torch.abs(min_val_neg), torch.abs(max_val_pos))
        scale = amax / 448
        return scale, zero_point


class PerTensorMinMaxObserver(UniformScalingObserver):

    min_val: torch.Tensor
    max_val: torch.Tensor

    def __init__(self, qspec: QuantizationSpec) -> None:
        super().__init__(qspec)

        self.dtype = qspec.dtype
        self.register_buffer("min_val", torch.tensor(float("inf")))
        self.register_buffer("max_val", torch.tensor(float("-inf")))

        self.qspec = qspec
        self.symmetric = qspec.symmetric
        self.scale_type = qspec.scale_type
        self.qscheme = qspec.qscheme
        self.quant_min, self.quant_max = calculate_qmin_qmax(qspec.dtype)

    def forward(self, x_orig: torch.Tensor) -> torch.Tensor:
        r"""Records the running minimum and maximum of ``x``."""
        if x_orig.numel() == 0:
            return x_orig

        x = x_orig.detach()  # avoid keeping autograd tape
        min_val_cur, max_val_cur = torch.aminmax(x)
        min_val = torch.min(min_val_cur, self.min_val)
        max_val = torch.max(max_val_cur, self.max_val)
        self.min_val.copy_(min_val)
        self.max_val.copy_(max_val)

        self.input_origin_type = x_orig.dtype
        self.min_val = self.min_val.to(self.input_origin_type)
        self.max_val = self.max_val.to(self.input_origin_type)
        return x_orig

    def extra_repr(self) -> str:
        return f"min_val={self.min_val}, max_val={self.max_val}"

    def reset_min_max_vals(self) -> None:
        """Resets the min/max values."""
        self.min_val.copy_(torch.tensor(float("inf")))
        self.max_val.copy_(torch.tensor(float("-inf")))

    def amax(self) -> torch.Tensor:
        return torch.maximum(torch.abs(self.min_val), torch.abs(self.max_val))


class PerChannelMinMaxObserver(UniformScalingObserver):

    min_val: torch.Tensor
    max_val: torch.Tensor

    def __init__(self, qspec: QuantizationSpec, eps: float = torch.finfo(torch.float32).eps) -> None:
        super().__init__(qspec)
        # TODO: check min_val.dtype

        self.dtype = qspec.dtype
        self.quant_dtype = {Dtype.bfloat16: torch.bfloat16, Dtype.float16: torch.float16}.get(self.dtype)
        self.register_buffer("min_val", torch.tensor(float("inf"), dtype=self.quant_dtype))
        self.register_buffer("max_val", torch.tensor(float("-inf"), dtype=self.quant_dtype))

        self.qspec = qspec
        self.symmetric = qspec.symmetric
        self.scale_type = qspec.scale_type
        self.ch_axis = qspec.ch_axis
        self.group_size = qspec.group_size
        self.qscheme = qspec.qscheme

        self.quant_min, self.quant_max = calculate_qmin_qmax(qspec.dtype)

    def forward(self, x_orig: torch.Tensor) -> torch.Tensor:
        return self._forward(x_orig)

    def _forward(self, x_orig: torch.Tensor) -> torch.Tensor:
        self.device = x_orig.device
        if x_orig.numel() == 0:
            return x_orig
        x = x_orig.detach()  # avoid keeping autograd tape
        min_val = self.min_val.to(self.device)
        max_val = self.max_val.to(self.device)
        x_dim = x.size()

        new_axis_list = [i for i in range(len(x_dim))]  # noqa: C416
        if self.ch_axis is not None:
            new_axis_list[self.ch_axis] = 0
        else:
            raise ValueError("ch_axis cannot be None")
        new_axis_list[0] = self.ch_axis
        y = x.permute(new_axis_list)
        # Need to match dtype of min/max because the updates to buffers
        # are done in place and types need to match for comparisons
        y = y.to(self.min_val.dtype)
        y = torch.flatten(y, start_dim=1)
        if min_val.numel() == 0 or max_val.numel() == 0:
            min_val, max_val = torch.aminmax(y, dim=1)
        else:
            min_val_cur, max_val_cur = torch.aminmax(y, dim=1)
            min_val = torch.min(min_val_cur, min_val)
            max_val = torch.max(max_val_cur, max_val)
        self.min_val.resize_(min_val.shape)
        self.max_val.resize_(max_val.shape)
        self.min_val.copy_(min_val)
        self.max_val.copy_(max_val)

        self.input_origin_type = x_orig.dtype
        self.min_val = self.min_val.to(self.input_origin_type)
        self.max_val = self.max_val.to(self.input_origin_type)
        return x_orig

    def extra_repr(self) -> str:
        return f"min_val={self.min_val}, max_val={self.max_val}"

    def reset_min_max_vals(self) -> None:
        """Resets the min/max values."""
        self.min_val = torch.tensor(float("inf")).to(torch.float16)
        self.max_val = torch.tensor(float("-inf")).to(torch.float16)
