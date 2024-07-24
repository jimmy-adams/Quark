#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import quark.torch.kernel  # noqa

from typing import Optional
import torch
from torch import nn
from quark.torch.quantization.config.type import Dtype
from quark.torch.quantization.config.config import QuantizationSpec
from quark.torch.quantization.nn.modules.quantize_linear import QuantLinear
from quark.torch.quantization.nn.modules.quantize_conv import QuantConv2d
from quark.torch.quantization.nn.modules.mixin import QuantMixin
from quark.torch.utils.log import ScreenLogger

logger = ScreenLogger(__name__)

__all__ = ["ExportLinear", "ExportConv2d"]

INT_QUANT_DTYPES = [Dtype.int2, Dtype.int4, Dtype.uint4, Dtype.int8, Dtype.uint8]


class ExportOperator(nn.Module):

    def init_quant_info(self, quant_module: QuantMixin) -> None:
        if quant_module.weight_qspec is not None and quant_module.weight_quantizer is not None:
            self.weight_scale = torch.nn.Parameter(quant_module.weight_quantizer.scale.to(torch.float),
                                                   requires_grad=False)
            if quant_module.weight_qspec.dtype in INT_QUANT_DTYPES:
                self.weight_zero_point = torch.nn.Parameter(quant_module.weight_quantizer.zero_point.to(torch.int),
                                                            requires_grad=False)

            self.weight_quant_min = getattr(quant_module.weight_quantizer, 'quant_min', None)
            self.weight_quant_max = getattr(quant_module.weight_quantizer, 'quant_max', None)

        if quant_module.input_qspec is not None and quant_module.input_quantizer is not None:
            self.input_scale = torch.nn.Parameter(quant_module.input_quantizer.scale.to(torch.float),
                                                  requires_grad=False)
            if quant_module.input_qspec.dtype in INT_QUANT_DTYPES:
                self.input_zero_point = torch.nn.Parameter(quant_module.input_quantizer.zero_point.to(torch.int),
                                                           requires_grad=False)

            self.input_quant_min = getattr(quant_module.input_quantizer, 'quant_min', None)
            self.input_quant_max = getattr(quant_module.input_quantizer, 'quant_max', None)

        if quant_module.output_qspec is not None and quant_module.output_quantizer is not None:
            self.output_scale = torch.nn.Parameter(quant_module.output_quantizer.scale.to(torch.float),
                                                   requires_grad=False)
            if quant_module.output_qspec.dtype in INT_QUANT_DTYPES:
                self.output_zero_point = torch.nn.Parameter(quant_module.output_quantizer.zero_point.to(torch.int),
                                                            requires_grad=False)

            self.output_quant_min = getattr(quant_module.output_quantizer, 'quant_min', None)
            self.output_quant_max = getattr(quant_module.output_quantizer, 'quant_max', None)

        if quant_module.bias_qspec is not None and quant_module.bias_quantizer is not None:
            self.bias_scale = torch.nn.Parameter(quant_module.bias_quantizer.scale.to(torch.float), requires_grad=False)
            if quant_module.bias_qspec.dtype in INT_QUANT_DTYPES:
                self.bias_zero_point = torch.nn.Parameter(quant_module.bias_quantizer.zero_point.to(torch.int),
                                                          requires_grad=False)

            self.bias_quant_min = getattr(quant_module.bias_quantizer, 'quant_min', None)
            self.bias_quant_max = getattr(quant_module.bias_quantizer, 'quant_max', None)

        self._input_qspec = quant_module.input_qspec
        self._output_qspec = quant_module.output_qspec
        self._weight_qspec = quant_module.weight_qspec
        self._bias_qspec = quant_module.bias_qspec

        # self.to_quantized_weight()
        # self.to_quantized_bias()

    @property
    def input_qspec(self) -> Optional[QuantizationSpec]:
        return self._input_qspec

    @property
    def output_qspec(self) -> Optional[QuantizationSpec]:
        return self._output_qspec

    @property
    def weight_qspec(self) -> Optional[QuantizationSpec]:
        return self._weight_qspec

    @property
    def bias_qspec(self) -> Optional[QuantizationSpec]:
        return self._bias_qspec

    def pack(self, to_pack: torch.Tensor, reorder: bool = True, tensor_type: str = "uint4") -> torch.Tensor:
        if tensor_type == "int4":
            to_pack += 8
        elif tensor_type == "uint4":
            pass
        else:
            return to_pack

        if reorder:
            order_map = [0, 2, 4, 6, 1, 3, 5, 7]
        else:
            order_map = [0, 1, 2, 3, 4, 5, 6, 7]
        pack_num = 8
        packed = torch.zeros(to_pack.shape[0], to_pack.shape[1] // pack_num, dtype=torch.int32, device=to_pack.device)
        new_c = to_pack.shape[1] // pack_num
        for c in range(new_c):
            for i in range(pack_num):
                packed_col = to_pack[:, c * pack_num + order_map[i]]
                packed[:, c] |= packed_col << (i * 4)
        return packed

    def to_quantized_weight(self) -> None:
        if (not hasattr(self, "weight")) or (self.weight is None):
            # logger.warning("There is no weight in this module, could not get quantized weight")
            return
        if self.weight_qspec is None:
            # logger.warning("There is no weight quantization info in this module, could not get quantized weight")
            return
        dtype = self.weight_qspec.dtype.value
        ch_axis = self.weight_qspec.ch_axis
        group_size = self.weight_qspec.group_size
        round_method = getattr(self.weight_qspec.round_method, "value", None)
        qscheme_str_name = getattr(self.weight_qspec.qscheme, "value", None)

        quant_min = self.weight_quant_min
        quant_max = self.weight_quant_max
        scale = self.weight_scale
        zero_point = getattr(self, "weight_zero_point", None)

        res = quark.torch.kernel.real_quantize(  # type: ignore[attr-defined]
            dtype, self.weight, scale, zero_point, ch_axis, group_size, quant_min, quant_max, round_method,
            qscheme_str_name)
        res = self.pack(res, reorder=True, tensor_type=dtype)
        assert isinstance(res, torch.Tensor)
        self.weight.data = res.data

    def to_quantized_bias(self) -> None:
        if (not hasattr(self, "bias")) or (self.bias is None):
            # logger.warning("There is no bias in this module, could not get quantized bias")
            return
        if self.bias_qspec is None:
            # logger.warning("There is no bias quantization info in this module, could not get quantized bias")
            return

        dtype = self.bias_qspec.dtype.value
        ch_axis = self.bias_qspec.ch_axis
        group_size = self.bias_qspec.group_size
        round_method = getattr(self.bias_qspec.round_method, "value", None)
        qscheme_str_name = getattr(self.bias_qspec.qscheme, "value", None)

        quant_min = self.bias_quant_min
        quant_max = self.bias_quant_max
        scale = self.bias_scale
        zero_point = getattr(self, "bias_zero_point", None)
        res = quark.torch.kernel.real_quantize(  # type: ignore[attr-defined]
            dtype, self.bias, scale, zero_point, ch_axis, group_size, quant_min, quant_max, round_method,
            qscheme_str_name)
        assert isinstance(res, torch.Tensor)
        res = self.pack(res, reorder=True, tensor_type=dtype)
        self.bias.data = res.data


class ExportLinear(nn.Linear, ExportOperator):
    """Exporting version of nn.Linear

    """

    def __init__(self, quant_linear: QuantLinear) -> None:
        bias = False if (quant_linear.bias is None) else True
        super(ExportLinear, self).__init__(quant_linear.in_features, quant_linear.out_features, bias)
        self.weight.data = quant_linear.weight.data
        self.weight.requires_grad_(False)
        if quant_linear.bias is not None:
            self.bias.data = quant_linear.bias.data
            self.bias.requires_grad_(False)
        self.init_quant_info(quant_linear)


class ExportConv2d(nn.Conv2d, ExportOperator):
    """Exporting version of nn.Conv2d

    """

    def __init__(self, quant_conv2d: QuantConv2d) -> None:
        bias = False if (quant_conv2d.bias is None) else True
        super(ExportConv2d, self).__init__(
            quant_conv2d.in_channels,
            quant_conv2d.out_channels,
            quant_conv2d.kernel_size,  # type: ignore
            quant_conv2d.stride,  # type: ignore
            quant_conv2d.padding,  # type: ignore
            quant_conv2d.dilation,  # type: ignore
            quant_conv2d.groups,
            bias,
            quant_conv2d.padding_mode)
        self.weight.data = quant_conv2d.weight.data
        self.weight.requires_grad_(False)
        if quant_conv2d.bias is not None and self.bias is not None:
            self.bias.data = quant_conv2d.bias.data
            self.bias.requires_grad_(False)
        self.init_quant_info(quant_conv2d)
