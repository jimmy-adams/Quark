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
from typing import Tuple, Optional, TYPE_CHECKING
from abc import ABC
import torch.nn as nn
import torch
if TYPE_CHECKING:
    from quark.torch.quantization.config.config import QuantizationSpec
from quark.torch.quantization.config.type import Dtype
from quark.torch.quantization.config.qparams_method import QParamsMethod, FP8QuantMethod, IntQuantMethod
from quark.torch.quantization.nn.utils import check_min_max_valid
from quark.torch.quantization.utils import calculate_qmin_qmax


class ObserverBase(ABC, nn.Module):
    r"""Base observer Module.
    Any observer implementation should derive from this class.

    Concrete observers should follow the same API. In forward, they will update
    the statistics of the observed Tensor.

    """

    # @abstractmethod
    def forward(self, x):
        pass

    # @abstractmethod
    def calculate_qparams(self, **kwargs):
        pass


class UniformQuantizationObserverBase(ObserverBase):

    def _calculate_qparams(
            self, min_val: torch.Tensor,
            max_val: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:

        # TODO setup eps when init and eps.dtype
        if not isinstance(self.eps, torch.Tensor):
            self.eps = torch.Tensor([1.0014e-05
                                     ]).to(min_val.device).to(torch.float16)

        if not check_min_max_valid(min_val, max_val):
            return torch.tensor([1.0],
                                device=min_val.device.type), torch.tensor(
                                    [0], device=min_val.device.type)

        quant_min, quant_max = self.quant_min, self.quant_max
        min_val_neg = torch.min(min_val, torch.zeros_like(min_val))
        max_val_pos = torch.max(max_val, torch.zeros_like(max_val))

        device = min_val_neg.device
        scale = torch.ones(min_val_neg.size(),
                           dtype=torch.float32,
                           device=device)
        zero_point = torch.zeros(min_val_neg.size(),
                                 dtype=torch.int64,
                                 device=device)

        # if (self.qscheme == torch.per_tensor_symmetric
        #         or self.qscheme == torch.per_channel_symmetric):
        if self.symmetric:
            max_val_pos = torch.max(-min_val_neg, max_val_pos)
            scale = max_val_pos / (float(quant_max - quant_min) / 2)

            scale = torch.max(scale, self.eps)
        # TODO:delete torch.scheme
        elif self.qscheme == torch.per_channel_affine_float_qparams:
            scale = (max_val - min_val) / float(quant_max - quant_min)
            scale = torch.where(scale > self.eps, scale,
                                torch.ones_like(scale))
            # We use the quantize function
            # xq = Round(Xf * inv_scale + zero_point),
            # setting zero_point to (-1 * min *inv_scale) we get
            # Xq = Round((Xf - min) * inv_scale)
            zero_point = -1 * min_val / scale
        else:
            scale = (max_val_pos - min_val_neg) / float(quant_max - quant_min)
            # TODO: reset eps's device
            self.eps = self.eps.to(scale.device)
            scale = torch.max(scale, self.eps)
            zero_point = quant_min - torch.round(min_val_neg / scale).to(
                torch.int)
            zero_point = torch.clamp(zero_point, quant_min, quant_max)

        # For scalar values, cast them to Tensors of size 1 to keep the shape
        # consistent with default values in FakeQuantize.
        if len(scale.shape) == 0:
            # TODO: switch to scale.item() after adding JIT support
            scale = torch.tensor([float(scale)],
                                 dtype=scale.dtype,
                                 device=device)
        if len(zero_point.shape) == 0:
            # TODO: switch to zero_point.item() after adding JIT support
            zero_point = torch.tensor([int(zero_point)],
                                      dtype=zero_point.dtype,
                                      device=device)
            if self.qscheme == torch.per_channel_affine_float_qparams:
                zero_point = torch.tensor([float(zero_point)],
                                          dtype=zero_point.dtype,
                                          device=device)

        return scale, zero_point


class MinMaxObserver(UniformQuantizationObserverBase):

    min_val: torch.Tensor
    max_val: torch.Tensor

    def __init__(self,
                 q_params_method: Optional[QParamsMethod] = None,
                 qspec: Optional[QuantizationSpec] = None,
                 eps=torch.finfo(torch.float32).eps) -> None:
        super().__init__()
        self.register_buffer("min_val",
                             torch.tensor(float("inf")).to(torch.float16))
        self.register_buffer("max_val",
                             torch.tensor(float("-inf")).to(torch.float16))

        self._q_params_method = q_params_method
        self.qspec = qspec
        self.symmetric = qspec.symmetric
        self.scale_type = qspec.scale_type
        self.eps = eps
        self.qscheme = qspec.qscheme
        self.quant_min, self.quant_max = qspec.quant_min, qspec.quant_max
        self.has_customized_qrange = qspec.has_customized_qrange
        if self.quant_min is None or self.quant_max is None:
            self.quant_min, self.quant_max = calculate_qmin_qmax(
                self.quant_min, self.quant_max, qspec.dtype)

    @classmethod
    def create_from(cls, qspec: QuantizationSpec):
        if qspec.dtype == Dtype.fp8_e4m3:
            obs = cls(FP8QuantMethod(), qspec)
        else:
            obs = cls(IntQuantMethod(), qspec)
        return obs

    def forward(self, x_orig: torch.Tensor) -> torch.Tensor:
        r"""Records the running minimum and maximum of ``x``."""
        if x_orig.numel() == 0:
            return x_orig
        x = x_orig.detach()  # avoid keeping autograd tape
        x = x.to(self.min_val.dtype)
        min_val_cur, max_val_cur = torch.aminmax(x)
        min_val = torch.min(min_val_cur, self.min_val)
        max_val = torch.max(max_val_cur, self.max_val)
        self.min_val.copy_(min_val)
        self.max_val.copy_(max_val)
        return x_orig

    def calculate_qparams(self) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""Calculates the quantization parameters."""
        return self._calculate_qparams(self.min_val, self.max_val)

    def extra_repr(self) -> str:
        return f"min_val={self.min_val}, max_val={self.max_val}"

    def reset_min_max_vals(self) -> None:
        """Resets the min/max values."""
        self.min_val.copy_(torch.tensor(float("inf")))
        self.max_val.copy_(torch.tensor(float("-inf")))

    def amax(self):
        return torch.maximum(torch.abs(self.min_val), torch.abs(self.max_val))


class PerChannelMinMaxObserver(UniformQuantizationObserverBase):

    min_val: torch.Tensor
    max_val: torch.Tensor

    def __init__(self,
                 q_params_method: Optional[QParamsMethod] = None,
                 qspec: Optional[QuantizationSpec] = None,
                 eps=torch.finfo(torch.float32).eps) -> None:
        super().__init__()
        # TODO: check min_val.dtype
        self.register_buffer("min_val",
                             torch.tensor(float("inf"), dtype=torch.float16))
        self.register_buffer("max_val",
                             torch.tensor(float("-inf"), dtype=torch.float16))

        self._q_params_method = q_params_method
        self.qspec = qspec
        self.symmetric = qspec.symmetric
        self.scale_type = qspec.scale_type
        self.eps = eps
        self.ch_axis = qspec.ch_axis
        self.group_size = qspec.group_size
        self.qscheme = qspec.qscheme

        self.quant_min, self.quant_max = qspec.quant_min, qspec.quant_max
        if self.quant_min is None or self.quant_max is None:
            self.quant_min, self.quant_max = calculate_qmin_qmax(
                self.quant_min, self.quant_max, qspec.dtype)

    @classmethod
    def create_from(cls, qspec: QuantizationSpec):
        if qspec.dtype == Dtype.fp8_e4m3:
            obs = cls(FP8QuantMethod(), qspec)
        else:
            obs = cls(IntQuantMethod(), qspec)
        return obs

    def forward(self, x_orig):
        return self._forward(x_orig)

    def _forward(self, x_orig):
        self.device = x_orig.device
        if x_orig.numel() == 0:
            return x_orig
        x = x_orig.detach()  # avoid keeping autograd tape
        min_val = self.min_val.to(self.device)
        max_val = self.max_val.to(self.device)
        x_dim = x.size()

        new_axis_list = [i for i in range(len(x_dim))]  # noqa: C416
        new_axis_list[self.ch_axis] = 0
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
        return x_orig

    def forward_per_group(self, x_orig):
        self.device = x_orig.device
        if x_orig.numel() == 0:
            return x_orig
        x = x_orig.detach()  # avoid keeping autograd tape
        min_val = self.min_val.to(self.device)
        max_val = self.max_val.to(self.device)
        x_dim = x.size()

        new_axis_list = [i for i in range(len(x_dim))]  # noqa: C416
        new_axis_list[self.ch_axis] = 0
        new_axis_list[0] = self.ch_axis
        y = x.permute(new_axis_list)
        # Need to match dtype of min/max because the updates to buffers
        # are done in place and types need to match for comparisons
        y = y.to(self.min_val.dtype)
        y = torch.flatten(y, start_dim=1)
        y_dim = y.shape
        if self.group_size and self.group_size > 1:
            y = y.view(-1, self.group_size, y_dim[1])
            if min_val.numel() == 0 or max_val.numel() == 0:
                min_val, max_val = torch.aminmax(y, dim=-1)
                min_val = min_val.min(dim=1, keepdim=True)
                max_val = max_val.max(dim=1, keepdim=True)
            else:
                min_val_cur, max_val_cur = torch.aminmax(y, dim=-1)
                min_val_cur = torch.min(min_val_cur, dim=1,
                                        keepdim=True).values
                max_val_cur = torch.max(max_val_cur, dim=1,
                                        keepdim=True).values
                min_val_cur = min_val_cur.expand(-1, self.group_size)
                max_val_cur = max_val_cur.expand(-1, self.group_size)
                min_val_cur = torch.flatten(min_val_cur)
                max_val_cur = torch.flatten(max_val_cur)
                min_val = torch.min(min_val_cur, min_val)
                max_val = torch.max(max_val_cur, max_val)
        else:
            if min_val.numel() == 0 or max_val.numel() == 0:
                min_val, max_val = torch.aminmax(y, dim=-1)
            else:
                min_val_cur, max_val_cur = torch.aminmax(y, dim=-1)
                min_val = torch.min(min_val_cur, min_val)
                max_val = torch.max(max_val_cur, max_val)
        self.min_val.resize_(min_val.shape)
        self.max_val.resize_(max_val.shape)
        self.min_val.copy_(min_val)
        self.max_val.copy_(max_val)
        return x_orig

    def calculate_qparams(self) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""Calculates the quantization parameters."""
        return self._calculate_qparams(self.min_val, self.max_val)

    def extra_repr(self) -> str:
        return f"min_val={self.min_val}, max_val={self.max_val}"

    def reset_min_max_vals(self) -> None:
        """Resets the min/max values."""
        self.min_val = torch.tensor(float("inf")).to(torch.float16)
        self.max_val = torch.tensor(float("-inf")).to(torch.float16)
