#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings
from typing import Optional, List, Tuple, Any, Dict
from torch.nn.common_types import _size_1_t, _size_2_t, _size_3_t

from torch import Tensor
from torch.nn.modules.utils import _pair
from torch.nn.modules.utils import _single
from torch.nn.modules.utils import _triple

__all__ = [
    "QuantizedConv1d", "QuantizedConv2d", "QuantizedConv3d", "QuantizedConvTranspose2d", "QuantizedConvTranspose3d"
]


class _QuantizedConvNd(nn.modules.conv._ConvNd):

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: Tuple[int, ...],
                 stride: Tuple[int, ...],
                 padding: Tuple[int, ...],
                 dilation: Tuple[int, ...],
                 transposed: bool,
                 output_padding: Tuple[int, ...],
                 groups: int,
                 bias: bool,
                 padding_mode: str,
                 rt_spec: Dict[str, Any] = {}) -> None:
        super().__init__(in_channels, out_channels, kernel_size, stride, padding, dilation, transposed, output_padding,
                         groups, bias, padding_mode)
        assert rt_spec, 'Runtime spec must be provided for quantized module'
        self.rt_spec = rt_spec
        self.weight_quantizer = rt_spec.get('weight_quantizer', None)
        if bias:
            self.bias_quantizer = rt_spec.get('bias_quantizer', None)

    @property
    def is_quantized(self) -> bool:
        return True


class _QuantizedConv(_QuantizedConvNd):
    _FLOAT_MODULE = torch.nn.Module

    def forward(self, input: Tensor) -> Tensor:
        quantized_weight = self.weight
        quantized_bias = self.bias
        if self.weight_quantizer:
            quantized_weight = self.weight_quantizer(self.weight)
        if self.bias_quantizer:
            quantized_bias = self.bias_quantizer(self.bias) if self.bias is not None else None
        return self._conv_forward(input, quantized_weight, quantized_bias)

    @classmethod
    def from_float(cls, mod: nn.Module, rt_spec: Dict[str, Any] = {}) -> nn.Module:
        """Create a qat module from a float module.

    Args:
      mod: The float module to be quantized.
          Must be one of type [nn.Conv1d, nn.Conv2d, nn.Conv3d]
      rt_spec (pytorch_nndct.quantization.config.RuntimeSpec):
          An object that specifies the quantizers and config for the module.
    """

        assert rt_spec, 'Runtime spec must be provided for quantized module'
        if type(mod) != cls._FLOAT_MODULE:
            warnings.warn('{} is expected to create from {}, but given {}.'.format(cls.__name__,
                                                                                   cls._FLOAT_MODULE.__name__,
                                                                                   type(mod).__name__))

        conv = cls(mod.in_channels,
                   mod.out_channels,
                   mod.kernel_size,
                   stride=mod.stride,
                   padding=mod.padding,
                   dilation=mod.dilation,
                   transposed=False,
                   output_padding=_pair(0),
                   groups=mod.groups,
                   bias=mod.bias is not None,
                   padding_mode=mod.padding_mode,
                   rt_spec=rt_spec)
        conv.weight = mod.weight
        conv.bias = mod.bias
        return conv


class QuantizedConv1d(_QuantizedConv):
    """A Conv1d module attached with FakeQuantizer modules for weight and bias,
    used for quantization aware training.

    The interface is adopted from `torch.nn.Conv1d`, please see
    https://pytorch.org/docs/stable/generated/torch.nn.Conv1d.html
    for documentation.

  """

    _FLOAT_MODULE = nn.Conv1d

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: _size_1_t,
                 stride: _size_1_t = 1,
                 padding: _size_1_t = 0,
                 dilation: _size_1_t = 1,
                 output_padding: _size_2_t = 0,
                 groups: int = 1,
                 bias: bool = True,
                 padding_mode: str = 'zeros',
                 rt_spec: Dict[str, Any] = {}) -> None:
        kernel_size = _single(kernel_size)
        stride = _single(stride)
        padding = _single(padding)
        output_padding = _single(output_padding)
        dilation = _single(dilation)
        super().__init__(in_channels, out_channels, kernel_size, stride, padding, dilation, False, output_padding,
                         groups, bias, padding_mode, rt_spec)

    def _conv_forward(self, input: Tensor, weight: Tensor, bias: Optional[Tensor]) -> torch.Tensor:
        if self.padding_mode != 'zeros':
            return F.conv1d(F.pad(input, self._reversed_padding_repeated_twice, mode=self.padding_mode), weight, bias,
                            self.stride, _single(0), self.dilation, self.groups)
        return F.conv1d(input, weight, bias, self.stride, self.padding, self.dilation, self.groups)


class QuantizedConv2d(_QuantizedConv):
    """A Conv2d module attached with FakeQuantizer modules for weight and bias,
    used for quantization aware training.

    The interface is adopted from `torch.nn.Conv2d`, please see
    https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html
    for documentation.

  """
    _FLOAT_MODULE = nn.Conv2d

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: _size_2_t,
                 stride: _size_2_t = 1,
                 padding: _size_2_t = 0,
                 dilation: _size_2_t = 1,
                 output_padding: _size_2_t = 0,
                 groups: int = 1,
                 bias: bool = True,
                 padding_mode: str = 'zeros',
                 rt_spec: Dict[str, Any] = {}) -> None:
        kernel_size = _pair(kernel_size)
        stride = _pair(stride)
        padding = _pair(padding)
        output_padding = _pair(output_padding)
        dilation = _pair(dilation)
        super().__init__(in_channels, out_channels, kernel_size, stride, padding, dilation, False, output_padding,
                         groups, bias, padding_mode, rt_spec)

    def _conv_forward(self, input: Tensor, weight: Tensor, bias: Optional[Tensor]) -> torch.Tensor:
        if self.padding_mode != 'zeros':
            return F.conv2d(F.pad(input, self._reversed_padding_repeated_twice, mode=self.padding_mode), weight, bias,
                            self.stride, _pair(0), self.dilation, self.groups)
        return F.conv2d(input, weight, bias, self.stride, self.padding, self.dilation, self.groups)


class QuantizedConv3d(_QuantizedConv):
    """A Conv3d module attached with FakeQuantizer modules for weight and bias,
    used for quantization aware training.

    The interface is adopted from `torch.nn.Conv3d`, please see
    https://pytorch.org/docs/stable/generated/torch.nn.Conv3d.html
    for documentation.

  """
    _FLOAT_MODULE = nn.Conv3d

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: _size_3_t,
        stride: _size_3_t = 1,
        padding: _size_3_t = 0,  # NOTE maybe? Union[str, _size_3_t] = 0
        dilation: _size_3_t = 1,
        output_padding: _size_3_t = 0,
        groups: int = 1,
        bias: bool = True,
        padding_mode: str = "zeros",
        rt_spec: Dict[str, Any] = {},
    ) -> None:
        kernel_size = _triple(kernel_size)
        stride = _triple(stride)
        padding = _triple(padding)
        dilation = _triple(dilation)
        output_padding = _triple(output_padding)
        super().__init__(in_channels, out_channels, kernel_size, stride, padding, dilation, False, _triple(0), groups,
                         bias, padding_mode, rt_spec)

    def _conv_forward(self, input: Tensor, weight: Tensor, bias: Optional[Tensor]) -> torch.Tensor:
        if self.padding_mode != "zeros":
            return F.conv3d(
                F.pad(input, self._reversed_padding_repeated_twice, mode=self.padding_mode),
                weight,
                bias,
                self.stride,
                _triple(0),
                self.dilation,
                self.groups,
            )
        return F.conv3d(input, weight, bias, self.stride, self.padding, self.dilation, self.groups)


# XXX(yuwang): Must first inherit from _QuantizedConvNd so that its
# __init__ will be selected for calling for super().__init__.
# Have to inherit nn.modules.conv._ConvTransposeMixin for PyTorch 1.4.
class _QuantizedConvTransposeNd(_QuantizedConvNd, nn.modules.conv._ConvTransposeMixin):
    _FLOAT_MODULE = torch.nn.Module

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Tuple[int, ...],
        stride: Tuple[int, ...],
        padding: Tuple[int, ...],
        output_padding: Tuple[int, ...],
        groups: int,
        bias: bool,
        dilation: Tuple[int, ...],
        padding_mode: str,
        rt_spec: Dict[str, Any] = {},
        dim: int = 1,
    ) -> None:
        super().__init__(in_channels, out_channels, kernel_size, stride, padding, dilation, True, output_padding,
                         groups, bias, padding_mode, rt_spec)

        self.dim = dim
        self._transpose_fn = [F.conv_transpose1d, F.conv_transpose2d, F.conv_transpose3d][dim - 1]

    def forward(self, input: torch.Tensor, output_size: Optional[List[int]] = None) -> torch.Tensor:
        if self.padding_mode != 'zeros':
            raise ValueError(f'Only `zeros` padding mode is supported for {self.__class__.__name__}')
        if isinstance(self.padding, str):
            raise ValueError(f'padding shoud be a Tuple/List of int, but receive {type(self.padding)}')

        output_padding = self._output_padding(input, output_size, list(self.stride), list(self.padding),
                                              list(self.kernel_size), self.dim)

        quantized_weight = self.weight_quantizer(self.weight)
        quantized_bias = self.bias_quantizer(self.bias) if self.bias is not None else None

        return self._transpose_fn(input, quantized_weight, quantized_bias, self.stride, self.padding, output_padding,
                                  self.groups, self.dilation)

    @classmethod
    def from_float(cls, mod: nn.Module, rt_spec: Dict[str, Any] = {}) -> nn.Module:
        """Create a qat module from a float module.

    Args:
      mod: A float module of type torch.nn.ConvTranspose1d/2d/3d.
      rt_spec (pytorch_nndct.quantization.config.RuntimeSpec):
          An object that specifies the quantizers and config for the module.
    """

        assert rt_spec, 'rt_spec must be provided for quantized module'
        if type(mod) != cls._FLOAT_MODULE:
            warnings.warn('{} is expected to create from {}, but given {}.'.format(cls.__name__,
                                                                                   cls._FLOAT_MODULE.__name__,
                                                                                   type(mod).__name__))

        conv_transpose = cls(mod.in_channels, mod.out_channels, mod.kernel_size, mod.stride, mod.padding,
                             mod.output_padding, mod.groups, mod.bias is not None, mod.dilation, mod.padding_mode,
                             rt_spec)
        conv_transpose.weight = mod.weight
        conv_transpose.bias = mod.bias
        return conv_transpose


class QuantizedConvTranspose2d(_QuantizedConvTransposeNd):
    """A ConvTranspose2d module attached with FakeQuantizer modules for weight and bias,
    used for quantization aware training.

  The interface is adopted from `torch.nn.ConvTranspose2d`, please see
  https://pytorch.org/docs/stable/generated/torch.nn.ConvTranspose2d.html
  for documentation.
  """

    _FLOAT_MODULE = nn.ConvTranspose2d

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: _size_2_t,
            stride: _size_2_t = 1,
            padding: _size_2_t = 0,  # NOTE maybe? Union[str, _size_2_t] = 0
            output_padding: _size_2_t = 0,
            groups: int = 1,
            bias: bool = True,
            dilation: _size_2_t = 1,
            padding_mode: str = 'zeros',
            rt_spec: Dict[str, Any] = {}) -> None:
        kernel_size = _pair(kernel_size)
        stride = _pair(stride)
        padding = _pair(padding)
        output_padding = _pair(output_padding)
        dilation = _pair(dilation)
        super().__init__(in_channels,
                         out_channels,
                         kernel_size,
                         stride,
                         padding,
                         output_padding,
                         groups,
                         bias,
                         dilation,
                         padding_mode,
                         rt_spec,
                         dim=2)


class QuantizedConvTranspose3d(_QuantizedConvTransposeNd):
    """A ConvTranspose3d module attached with FakeQuantizer modules for weight and bias,
    used for quantization aware training.

  The interface is adopted from `torch.nn.ConvTranspose3d`, please see
  https://pytorch.org/docs/stable/generated/torch.nn.ConvTranspose2d.html
  for documentation.
  """

    _FLOAT_MODULE = nn.ConvTranspose3d

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: _size_3_t,
            stride: _size_3_t = 1,
            padding: _size_3_t = 0,  # NOTE maybe? Union[str, _size_3_t]
            output_padding: _size_3_t = 0,
            groups: int = 1,
            bias: bool = True,
            dilation: _size_3_t = 1,
            padding_mode: str = 'zeros',
            rt_spec: Dict[str, Any] = {}) -> None:
        kernel_size = _triple(kernel_size)
        stride = _triple(stride)
        padding = _triple(padding)
        dilation = _triple(dilation)
        output_padding = _triple(output_padding)
        super().__init__(in_channels,
                         out_channels,
                         kernel_size,
                         stride,
                         padding,
                         output_padding,
                         groups,
                         bias,
                         dilation,
                         padding_mode,
                         rt_spec,
                         dim=3)
