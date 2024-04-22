#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import torch
from typing import Any, Union
from torch.autograd import Function
from .extensions import kernel_ext


class QuantE4M3Function(Function):

    @staticmethod
    def forward(ctx: Any, inputs: torch.Tensor, amax: Union[float, None] = None) -> Any:  # type: ignore
        assert (kernel_ext is not None), "kernel_ext compile error"

        if amax is None:
            # outputs = kernel_ext.quant_fp8_e4m3(inputs)
            outputs = inputs.to(torch.float8_e4m3fn)
        else:
            scale = 448.0 / amax
            # outputs = kernel_ext.quant_fp8_e4m3(inputs * scale)
            outputs = (inputs * scale).to(torch.float8_e4m3fn)
        return outputs

    @staticmethod
    def backward(ctx: Any, grad_outputs: torch.Tensor) -> Any:  # type: ignore
        return grad_outputs


class DequantE4M3Function(Function):

    @staticmethod
    def forward(ctx: Any, inputs: torch.Tensor, amax: Union[float, None] = None) -> Any:  # type: ignore
        assert (kernel_ext is not None), "kernel_ext compile error"

        if amax is None:
            # outputs = kernel_ext.dequant_fp8_e4m3(inputs)
            outputs = inputs.to(torch.float16)
        else:
            scale = 448.0 / amax
            # outputs = kernel_ext.dequant_fp8_e4m3(inputs) / scale
            outputs = inputs.to(torch.float16) / scale

        return outputs

    @staticmethod
    def backward(ctx: Any, grad_outputs: torch.Tensor) -> Any:  # type: ignore
        return grad_outputs


class QuantDequantE4M3Function(Function):

    @staticmethod
    def forward(ctx: Any, inputs: torch.Tensor, amax: Union[float, None] = None) -> torch.Tensor:  # type: ignore
        assert (kernel_ext is not None), "kernel_ext compile error"
        dtype = inputs.dtype
        if amax is None:
            outputs = (inputs).to(torch.float8_e4m3fn).to(dtype)
            # outputs = kernel_ext.dequant_fp8_e4m3(kernel_ext.quant_fp8_e4m3(inputs)).to(dtype)
        else:
            scale = 448.0 / amax
            outputs = (inputs * scale).to(torch.float8_e4m3fn).to(dtype) / scale
            # outputs = kernel_ext.dequant_fp8_e4m3(kernel_ext.quant_fp8_e4m3(inputs * scale)).to(dtype) / scale
        return outputs

    @staticmethod
    def backward(ctx: Any, grad_outputs: torch.Tensor) -> Any:  # type: ignore
        return grad_outputs


class FakeQuantizePerTensorAffine(Function):

    @staticmethod
    def forward(  # type: ignore
            ctx: Any, inputs: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor, quant_min: int,
            quant_max: int, round_mode: int) -> Any:
        assert (kernel_ext is not None), "kernel_ext compile error"

        outputs = kernel_ext.fake_quantize_per_tensor_affine(inputs, scale, zero_point, quant_min, quant_max,
                                                             round_mode)
        return outputs

    @staticmethod
    def backward(ctx: Any, grad_outputs: torch.Tensor) -> Any:  # type: ignore
        return grad_outputs


fake_quantize_per_tensor_affine = FakeQuantizePerTensorAffine.apply
quant_fp8_e4m3 = QuantE4M3Function.apply
dequant_fp8_e4m3 = DequantE4M3Function.apply
quant_dequant_fp8_e4m3 = QuantDequantE4M3Function.apply
