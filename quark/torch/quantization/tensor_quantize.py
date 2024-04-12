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

from typing import Optional, List, Dict, Any, Union
from abc import ABC, abstractmethod
import torch
import torch.nn as nn
from quark.torch.quantization.observer.observer import PerTensorMinMaxObserver
from quark.torch.quantization.config.config import QuantizationSpec
from quark.torch.quantization.config.type import Dtype, QSchemeType
# from quark.torch.quantization.kernel.fp8 import OFP8


class FakeQuantizeBase(ABC, nn.Module):
    r"""Base fake quantize module.

    Base fake quantize module
    Any fake quantize implementation should derive from this class.

    Concrete fake quantize module should follow the same API. In forward, they will update
    the statistics of the observed Tensor and fake quantize the input. They should also provide a
    `calculate_qparams` function that computes the quantization parameters given
    the collected statistics.

    """

    fake_quant_enabled: torch.Tensor
    observer_enabled: torch.Tensor

    def __init__(self):
        """Set fake_quant_enabled and observer_enabled."""
        super().__init__()
        # fake_quant_enabled and observer_enabled are buffers to support their
        # replication in DDP. Data type is uint8 because NCCL does not support
        # bool tensors.
        self.register_buffer('fake_quant_enabled', torch.tensor([1], dtype=torch.uint8))
        self.register_buffer('observer_enabled', torch.tensor([1], dtype=torch.uint8))

    @abstractmethod
    def forward(self, x):
        pass

    @abstractmethod
    def calculate_qparams(self, **kwargs):
        pass

    def enable_fake_quant(self, enabled: bool = True) -> None:
        self.fake_quant_enabled[0] = 1 if enabled else 0

    def disable_fake_quant(self):
        self.enable_fake_quant(False)

    def enable_observer(self, enabled: bool = True) -> None:
        self.observer_enabled[0] = 1 if enabled else 0

    def disable_observer(self):
        self.enable_observer(False)

    @property
    def is_enabled(self):
        return self.observer_enabled[0].item() == 1 or self.fake_quant_enabled[0].item() == 1


def _get_num_bits(dtype):
    if dtype in [Dtype.int4, Dtype.uint4]:
        return 4
    elif dtype == Dtype.int8:
        return 8
    elif dtype == Dtype.fp8_e4m3:
        return (4, 3)
    else:
        raise TypeError()


class FakeQuantize(FakeQuantizeBase):
    scale: torch.Tensor
    zero_point: torch.Tensor

    def __init__(
        self,
        quant_spec: QuantizationSpec,
    ):
        super().__init__()
        # Populate observer_kwargs
        self.activation_post_process = self.create_observer(quant_spec)
        # TODO: keeping self.quant_min/max for BC; remove after a couple releases
        # Users should use self.activation_post_process.quant_min
        if quant_spec.dtype in [Dtype.int4, Dtype.uint4, Dtype.int8]:
            self.quant_min = self.activation_post_process.quant_min
            self.quant_max = self.activation_post_process.quant_max

            zero_point_dtype = torch.int
            self.register_buffer('scale', torch.tensor([1.0], dtype=torch.float))
            self.register_buffer('zero_point', torch.tensor([0], dtype=zero_point_dtype))
        elif quant_spec.dtype == Dtype.fp8_e4m3:
            self.register_buffer('amax', torch.tensor([0.0], dtype=torch.float))
            self.maxbound = 448.0

        if quant_spec.dtype in [Dtype.int4, Dtype.uint4, Dtype.int8, Dtype.fp8_e4m3]:
            self._num_bits = _get_num_bits(quant_spec.dtype)

        self.dtype = quant_spec.dtype
        self.qscheme = quant_spec.qscheme
        self.ch_axis = quant_spec.ch_axis
        self.group_size = quant_spec.group_size
        self.device = None

        self.round_method: Optional[int] = None
        if quant_spec.dtype in [Dtype.int4, Dtype.uint4, Dtype.int8]:
            assert quant_spec.rount_method
            self.round_method = quant_spec.rount_method

        self.is_dynamic = quant_spec.is_dynamic

    @staticmethod
    def create_observer(quant_spec: QuantizationSpec):
        return quant_spec.observer_cls.create_from(quant_spec)

    def calculate_qparams(self):
        return self.activation_post_process.calculate_qparams()

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        self.device = X.device

        if self.dtype in [Dtype.bfloat16, Dtype.float16]:
            quant_dtype = {Dtype.bfloat16: torch.bfloat16, Dtype.float16: torch.float16}.get(self.dtype)
            origin_type = X.dtype
            if origin_type != quant_dtype:
                X = X.to(quant_dtype)
                X = X.to(origin_type)
        elif self.dtype in [Dtype.int4, Dtype.uint4, Dtype.int8]:
            origin_type = X.dtype

            if self.qscheme in [QSchemeType.per_group] and (self.observer_enabled[0] == 1
                                                            or self.fake_quant_enabled[0] == 1):
                org_x_shape = X.shape
                if self.group_size > 0:
                    assert org_x_shape[-1] % self.group_size == 0
                    X = X.reshape(-1, self.group_size)
                assert X.dim() == 2

                self.scale = self.scale.reshape(-1)
                self.zero_point = self.zero_point.reshape(-1)

            # Do observation
            if self.observer_enabled[0] == 1:
                self.activation_post_process(X.detach())
                _scale, _zero_point = self.calculate_qparams()
                _scale, _zero_point = _scale.to(self.device), _zero_point.to(self.device)
                if self.scale.shape != _scale.shape:
                    self.scale.resize_(_scale.shape)
                    self.zero_point.resize_(_zero_point.shape)
                self.scale.copy_(_scale)
                self.zero_point.copy_(_zero_point)
                self.scale = self.scale.to(self.device).to(_scale.dtype)
                self.zero_point = self.zero_point.to(self.device).to(_zero_point.dtype)

            # Do fake quantize
            if self.fake_quant_enabled[0] == 1:
                if self.is_dynamic:
                    min_val_cur, max_val_cur = torch.aminmax(X)
                    _scale, _zero_point = self.activation_post_process._calculate_qparams(min_val_cur, max_val_cur)
                    _scale, _zero_point = _scale.to(self.device), _zero_point.to(self.device)
                    if self.scale.shape != _scale.shape:
                        self.scale.resize_(_scale.shape)
                        self.zero_point.resize_(_zero_point.shape)
                    self.scale.copy_(_scale)
                    self.zero_point.copy_(_zero_point).to(self.device)
                    self.scale = self.scale.to(self.device)
                    self.zero_point = self.zero_point.to(self.device)
                # TODO: support round method
                assert self.round_method == 8
                dtype_bak = X.dtype
                if dtype_bak == torch.bfloat16:
                    X = X.to(torch.float)
                if self.qscheme == QSchemeType.per_tensor:
                    X = torch.fake_quantize_per_tensor_affine(X, self.scale.to(torch.float),
                                                              self.zero_point.to(torch.int), self.quant_min,
                                                              self.quant_max)
                elif self.qscheme in [QSchemeType.per_channel, QSchemeType.per_group]:
                    X = torch.fake_quantize_per_channel_affine(X, self.scale.to(torch.float),
                                                               self.zero_point.to(torch.int), self.ch_axis,
                                                               self.quant_min, self.quant_max)
                else:
                    ValueError(f"Do not support QSchema as {self.qscheme}")
                if dtype_bak == torch.bfloat16:
                    X = X.to(dtype_bak)

            if self.qscheme in [QSchemeType.per_group] and ((self.observer_enabled[0] == 1) or
                                                            (self.fake_quant_enabled[0] == 1)):
                X = X.reshape(org_x_shape)
                self.scale = self.scale.reshape(X.shape[0], -1)
                self.zero_point = self.zero_point.reshape(X.shape[0], -1)

            X = X.to(origin_type)

        elif self.dtype == Dtype.fp8_e4m3:
            assert isinstance(self.activation_post_process, PerTensorMinMaxObserver)
            if self.observer_enabled[0] == 1:
                self.activation_post_process(X.detach())
                _amax = self.activation_post_process.amax()
                if self.amax.shape != _amax.shape:
                    self.amax.resize_(_amax.shape)
                self.amax.copy_(_amax)
            if self.fake_quant_enabled[0] == 1:
                dtype = X.dtype
                scale = X.abs().max() / 448
                X = (X / scale).to(torch.float8_e4m3fn).to(dtype) * scale
                # X, sx = OFP8.quantize(X)
                # X = OFP8.dequantize(X, sx).to(dtype)
                # TODO: @Hongwei change the FP8 fake quant method

        return X

    def extra_repr(self) -> str:
        if self.dtype == Dtype.fp8_e4m3:
            return 'fake_quant_enabled={}, observer_enabled={}, ' \
                   'maxbound={}, dtype={}, qscheme={}, ch_axis={}, '.format(
                       self.fake_quant_enabled, self.observer_enabled,
                       self.maxbound, self.dtype, self.qscheme, self.ch_axis)

        else:
            return 'fake_quant_enabled={}, observer_enabled={}, ' \
                   'quant_min={}, quant_max={}, dtype={}, qscheme={}, ch_axis={}, ' \
                   'scale={}, zero_point={}'.format(
                       self.fake_quant_enabled, self.observer_enabled,
                       self.activation_post_process.quant_min, self.activation_post_process.quant_max,
                       self.dtype, self.qscheme, self.ch_axis, self.scale, self.zero_point)

    def _save_to_state_dict(self, destination: Dict[str, Union[torch.nn.Parameter, torch.Tensor]], prefix: str,
                            keep_vars: bool) -> None:
        # We cannot currently register scalar values as buffers, so need to manually
        # specify serialization here.
        super()._save_to_state_dict(destination, prefix, keep_vars)
        if self.dtype == Dtype.fp8_e4m3:
            destination[prefix + 'amax'] = self.amax
        elif self.dtype in [Dtype.int4, Dtype.uint4, Dtype.int8]:
            destination[prefix + 'scale'] = self.scale
            destination[prefix + 'zero_point'] = self.zero_point

    def _load_from_state_dict(self, state_dict: Dict[str, Union[torch.nn.Parameter, torch.Tensor]], prefix: str,
                              local_metadata: Dict[str, Any], strict: bool, missing_keys: List[str],
                              unexpected_keys: List[str], error_msgs: List[str]) -> None:
        # Removing this function throws an error that the the size of the loaded tensor does not match the original size
        # i.e., These buffers start out with numel 0 and become numel 1 once they have their first forward pass.
        local_state = ['scale', 'zero_point']
        for name in local_state:
            key = prefix + name
            if key in state_dict:
                val = state_dict[key]
                # Custom handling to allow loading scale and zero_point
                # of size N into uninitialized buffers of size 0. The
                # buffers are resized here, and the values are copied in
                # the default state_dict loading code of the parent.
                if name == 'scale':
                    self.scale.resize_(val.shape)
                else:
                    assert name == 'zero_point'
                    self.zero_point.resize_(val.shape)
                # For torchscript module we need to update the attributes here since we do not
                # call the `_load_from_state_dict` function defined module.py
                if torch.jit.is_scripting():  # type: ignore[attr-defined]
                    if name == 'scale':
                        self.scale.copy_(val)
                    else:
                        assert name == 'zero_point'
                        self.zero_point.copy_(val)
            elif strict:
                missing_keys.append(key)

        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                                      error_msgs)

    def export_amax(self):
        """
        Adapter for GPU export
        """
        # Support fp8 so far
        assert self.dtype == Dtype.fp8_e4m3
        if self.amax is None:
            return None

        if not hasattr(self, "_amax_shape_for_export"):
            amax = self.amax
        else:
            amax = self.amax.reshape(self._amax_shape_for_export)
        amax[amax == 0] = self.maxbound
        return amax

    @property
    def num_bits(self):
        return self._num_bits

    @num_bits.setter
    def num_bits(self, value):
        self._num_bits = value

    @property
    def block_sizes(self):
        """Return block_sizes for quantization."""
        return self.group_size

    @block_sizes.setter
    def block_sizes(self, value):
        self._axis = None
        self.group_size = value


class SequentialFakeQuantize(nn.Sequential):
    pass
