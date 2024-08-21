#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

# type: ignore

from functools import partial
import torch
from torch.types import Number
from typing import Optional, Any
from .extensions import kernel_ext
from torch.library import Library, impl, impl_abstract
from quark.torch.quantization.config.type import QSchemeType, Dtype
from quark.torch.quantization.utils import get_dtype_params, reshape_to_blocks, t_exponent
from quark.torch.utils.log import ScreenLogger

logger = ScreenLogger(__name__)

__all__ = [
    "quant_fp8_e4m3", "dequant_fp8_e4m3", "quant_fp8_e4m3_with_scale", "dequant_fp8_e4m3_with_scale", "quant_fp8_e5m2",
    "dequant_fp8_e5m2", "quant_fp8_e5m2_with_scale", "dequant_fp8_e5m2_with_scale", "fake_quantize"
]

# namespace
quant_scope_lib = Library("quark", "DEF")

quant_scope_lib.define("quant_fp8_e4m3(Tensor x) -> Tensor")


@impl(quant_scope_lib, "quant_fp8_e4m3", "CompositeExplicitAutograd")
def quant_fp8_e4m3(inputs: torch.Tensor) -> torch.Tensor:
    inputs = torch.clamp(inputs, min=-448, max=448)
    return inputs.to(torch.float8_e4m3fn)


quant_scope_lib.define("quant_fp8_e5m2(Tensor x) -> Tensor")


@impl(quant_scope_lib, "quant_fp8_e5m2", "CompositeExplicitAutograd")
def quant_fp8_e5m2(inputs: torch.Tensor) -> torch.Tensor:
    inputs = torch.clamp(inputs, min=-57344, max=57344)
    return inputs.to(torch.float8_e5m2)


quant_scope_lib.define("dequant_fp8_e4m3(Tensor x) -> Tensor")


@impl(quant_scope_lib, "dequant_fp8_e4m3", "CompositeExplicitAutograd")
def dequant_fp8_e4m3(inputs: torch.Tensor) -> torch.Tensor:
    return inputs.to(torch.float16)


quant_scope_lib.define("dequant_fp8_e5m2(Tensor x) -> Tensor")


@impl(quant_scope_lib, "dequant_fp8_e5m2", "CompositeExplicitAutograd")
def dequant_fp8_e5m2(inputs: torch.Tensor) -> torch.Tensor:
    return inputs.to(torch.float16)


quant_scope_lib.define("quant_fp8_e4m3_with_scale(Tensor x, float scale) -> Tensor")


@impl(quant_scope_lib, "quant_fp8_e4m3_with_scale", "CompositeExplicitAutograd")
def quant_fp8_e4m3_with_scale(inputs: torch.Tensor, scale: float) -> torch.Tensor:
    inputs = inputs / scale
    inputs = torch.clamp(inputs, min=-448, max=448)
    return inputs.to(torch.float8_e4m3fn)


quant_scope_lib.define("quant_fp8_e5m2_with_scale(Tensor x, float scale) -> Tensor")


@impl(quant_scope_lib, "quant_fp8_e5m2_with_scale", "CompositeExplicitAutograd")
def quant_fp8_e5m2_with_scale(inputs: torch.Tensor, scale: float) -> torch.Tensor:
    inputs = inputs / scale
    inputs = torch.clamp(inputs, min=-57344, max=57344)
    return inputs.to(torch.float8_e5m2)


quant_scope_lib.define("dequant_fp8_e4m3_with_scale(Tensor x, float scale) -> Tensor")


@impl(quant_scope_lib, "dequant_fp8_e4m3_with_scale", "CompositeExplicitAutograd")
def dequant_fp8_e4m3_with_scale(inputs: torch.Tensor, scale: float) -> torch.Tensor:
    return inputs.to(torch.float16) * scale


quant_scope_lib.define("dequant_fp8_e5m2_with_scale(Tensor x, float scale) -> Tensor")


@impl(quant_scope_lib, "dequant_fp8_e5m2_with_scale", "CompositeExplicitAutograd")
def dequant_fp8_e5m2_with_scale(inputs: torch.Tensor, scale: float) -> torch.Tensor:
    return inputs.to(torch.float16) * scale


quant_scope_lib.define("quant_dequant_fp8_e4m3(Tensor x) -> Tensor")


@impl(quant_scope_lib, "quant_dequant_fp8_e4m3", "CompositeExplicitAutograd")
def quant_dequant_fp8_e4m3(inputs: torch.Tensor) -> torch.Tensor:
    inputs_type = inputs.dtype
    inputs = torch.clamp(inputs, min=-448, max=448)
    outputs = (inputs).to(torch.float8_e4m3fn).to(inputs_type)
    return outputs


quant_scope_lib.define("quant_dequant_fp8_e5m2(Tensor x) -> Tensor")


@impl(quant_scope_lib, "quant_dequant_fp8_e5m2", "CompositeExplicitAutograd")
def quant_dequant_fp8_e5m2(inputs: torch.Tensor) -> torch.Tensor:
    inputs_type = inputs.dtype
    inputs = torch.clamp(inputs, min=-57344, max=57344)
    outputs = (inputs).to(torch.float8_e5m2).to(inputs_type)
    return outputs


quant_scope_lib.define(
    "fake_quantize(str quant_dtype, Tensor inputs, Tensor scale, Tensor zero_point, int axis, int group_size, float quant_min, float quant_max, int round_mode, str qscheme, str mx_element_dtype) -> Tensor"
)


@impl(quant_scope_lib, "fake_quantize", "CompositeExplicitAutograd")
def fake_quantize(quant_dtype: str, inputs: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor, axis: int,
                  group_size: int, quant_min: float, quant_max: float, round_mode: int, qscheme: str,
                  mx_element_dtype: str) -> torch.Tensor:
    fake_quantizers = {
        Dtype.int4.value: fake_quantize_int,
        Dtype.uint4.value: fake_quantize_int,
        Dtype.int8.value: fake_quantize_int,
        Dtype.uint8.value: fake_quantize_int,
        Dtype.fp8_e4m3.value: fake_quantize_fp8_e4m3,
        Dtype.fp8_e5m2.value: fake_quantize_fp8_e5m2,
        Dtype.bfloat16.value: fake_quantize_with_dtype_convert,
        Dtype.float16.value: fake_quantize_with_dtype_convert,
        Dtype.mx.value: fake_quantize_mx,
        Dtype.mx6.value: partial(fake_quantize_mx6_mx9, quant_bit=5),
        Dtype.mx9.value: partial(fake_quantize_mx6_mx9, quant_bit=8),
    }

    if quant_dtype not in fake_quantizers:
        logger.error(f"Unsupported Quant Data Type: {quant_dtype}")  # pragma: no cover

    return fake_quantizers[quant_dtype](inputs,
                                        scale=scale,
                                        zero_point=zero_point,
                                        axis=axis,
                                        group_size=group_size,
                                        quant_min=quant_min,
                                        quant_max=quant_max,
                                        round_mode=round_mode,
                                        qscheme=qscheme,
                                        quant_dtype=quant_dtype,
                                        mx_element_dtype=mx_element_dtype)


@impl_abstract("quark::fake_quantize")
def _(quant_dtype: str, inputs: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor, axis: int, group_size: int,
      quant_min: float, quant_max: float, round_mode: int, qscheme: str, mx_element_dtype: str) -> torch.Tensor:
    return torch.empty_like(inputs)


def fake_quantize_int(inputs: torch.Tensor,
                      scale: Optional[torch.Tensor] = None,
                      zero_point: Optional[torch.Tensor] = None,
                      axis: Optional[int] = None,
                      group_size: Optional[int] = None,
                      quant_min: Optional[float] = None,
                      quant_max: Optional[float] = None,
                      round_mode: Optional[int] = None,
                      qscheme: Optional[str] = None,
                      quant_dtype: Optional[str] = None,
                      **kwargs: Any) -> torch.Tensor:
    quant_min = int(quant_min)
    quant_max = int(quant_max)
    if qscheme == QSchemeType.per_tensor.value:
        return fake_quantize_int_per_tensor_affine(inputs, scale, zero_point, quant_min, quant_max, round_mode)
    elif qscheme == QSchemeType.per_channel.value:
        return fake_quantize_int_per_channel_affine(inputs, scale, zero_point, axis, quant_min, quant_max, round_mode)
    elif qscheme == QSchemeType.per_group.value:
        return fake_quantize_int_per_group_affine(inputs, scale, zero_point, axis, group_size, quant_min, quant_max,
                                                  round_mode)
    else:
        logger.error(f"Unsupported QuantSchema: {qscheme} for quant_dtype: {quant_dtype}")  # pragma: no cover


def fake_quantize_fp8_e4m3(inputs: torch.Tensor,
                           scale: Optional[torch.Tensor] = None,
                           axis: Optional[int] = None,
                           qscheme: Optional[str] = None,
                           quant_dtype: Optional[str] = None,
                           **kwargs: Any) -> torch.Tensor:
    if qscheme == QSchemeType.per_tensor.value:
        return fake_quantize_fp8_e4m3_per_tensor_with_scale(inputs, scale)
    elif qscheme == QSchemeType.per_channel.value:
        return fake_quantize_fp8_e4m3_per_channel_with_scale(inputs, scale, axis)
    else:
        logger.error(f"Unsupported QuantSchema: {qscheme} for quant_dtype: {quant_dtype}")  # pragma: no cover


def fake_quantize_fp8_e5m2(inputs: torch.Tensor,
                           scale: Optional[torch.Tensor] = None,
                           axis: Optional[int] = None,
                           qscheme: Optional[str] = None,
                           quant_dtype: Optional[str] = None,
                           **kwargs: Any) -> torch.Tensor:
    if qscheme == QSchemeType.per_tensor.value:
        return fake_quantize_fp8_e5m2_per_tensor_with_scale(inputs, scale)
    elif qscheme == QSchemeType.per_channel.value:
        return fake_quantize_fp8_e5m2_per_channel_with_scale(inputs, scale, axis)
    else:
        logger.error(f"Unsupported QuantSchema: {qscheme} for quant_dtype: {quant_dtype}")  # pragma: no cover


def fake_quantize_with_dtype_convert(inputs: torch.Tensor,
                                     quant_dtype: Optional[str] = None,
                                     **kwargs: Any) -> torch.Tensor:
    return _fake_quantize_with_dtype_convert(inputs, quant_dtype)


def fake_quantize_fp8_per_tensor_with_scale(inputs: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype,
                                            max_value: Number) -> torch.Tensor:
    inputs_type = inputs.dtype
    inputs = inputs / scale
    inputs = torch.clamp(inputs, min=-max_value, max=max_value)
    return inputs.to(dtype).to(inputs_type) * scale


fake_quantize_fp8_e4m3_per_tensor_with_scale = partial(fake_quantize_fp8_per_tensor_with_scale,
                                                       dtype=torch.float8_e4m3fn,
                                                       max_value=448)
fake_quantize_fp8_e5m2_per_tensor_with_scale = partial(fake_quantize_fp8_per_tensor_with_scale,
                                                       dtype=torch.float8_e5m2,
                                                       max_value=57344)


def fake_quantize_fp8_per_channel_with_scale(inputs: torch.Tensor, scale: torch.Tensor, axis: int, dtype: torch.dtype,
                                             max_value: Number) -> torch.Tensor:
    inputs_type = inputs.dtype
    scale = scale.to(inputs_type).to(inputs.device)
    if axis >= 0:
        for k in range(inputs.dim() - axis - 1):
            scale = scale.unsqueeze(-1)
    else:
        for k in range(-1 - axis):
            scale = scale.unsqueeze(-1)
    inputs = inputs / scale
    inputs = torch.clamp(inputs, min=-max_value, max=max_value)
    return inputs.to(dtype).to(inputs_type) * scale


fake_quantize_fp8_e4m3_per_channel_with_scale = partial(fake_quantize_fp8_per_channel_with_scale,
                                                        dtype=torch.float8_e4m3fn,
                                                        max_value=448)
fake_quantize_fp8_e5m2_per_channel_with_scale = partial(fake_quantize_fp8_per_channel_with_scale,
                                                        dtype=torch.float8_e5m2,
                                                        max_value=57344)


def fake_quantize_int_per_tensor_affine(inputs: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor,
                                        quant_min: int, quant_max: int, round_mode: int) -> torch.Tensor:
    inputs_type = inputs.dtype
    scale_type = scale.dtype
    if inputs_type != torch.float:
        inputs = inputs.to(torch.float)
    if scale_type != inputs.dtype:
        scale = scale.to(inputs.dtype)
    if kernel_ext is not None and inputs.device != torch.device('cpu'):
        if scale.device != inputs.device:
            scale = scale.to(inputs.device)
        if zero_point.device != inputs.device:
            zero_point = zero_point.to(inputs.device)
        inputs = inputs.contiguous()
        res = kernel_ext.fake_quantize_per_tensor_affine(inputs, scale, zero_point, quant_min, quant_max, round_mode)
    else:
        res = torch.fake_quantize_per_tensor_affine(inputs, scale, zero_point, quant_min, quant_max)
    if inputs_type != res.dtype:
        res = res.to(inputs_type)
    if scale_type != scale.dtype:
        scale = scale.to(scale_type)
    return res


def fake_quantize_int_per_channel_affine(inputs: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor, axis: int,
                                         quant_min: int, quant_max: int, round_mode: int) -> torch.Tensor:
    inputs_type = inputs.dtype
    scale_type = scale.dtype
    if inputs_type != torch.float:
        inputs = inputs.to(torch.float)
    if scale_type != inputs.dtype:
        scale = scale.to(inputs.dtype)
    res = torch.fake_quantize_per_channel_affine(inputs, scale, zero_point, axis, quant_min, quant_max)
    if inputs_type != res.dtype:
        res = res.to(inputs_type)
    if scale_type != scale.dtype:
        scale = scale.to(scale_type)
    return res


def fake_quantize_int_per_group_affine(inputs: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor, axis: int,
                                       group_size: int, quant_min: int, quant_max: int,
                                       round_mode: int) -> torch.Tensor:
    # Reshape input tensor to [-1, group_size] and then use per channel kernel"
    inputs_dim = inputs.size()
    new_axis_list = [i for i in range(len(inputs_dim))]  # noqa: C416

    new_axis_list[axis] = -1
    new_axis_list[-1] = axis

    inputs = inputs.permute(new_axis_list)
    inputs_shape = inputs.shape
    if group_size > 0:
        inputs = inputs.reshape(-1, group_size)

    inputs_type = inputs.dtype
    scale_type = scale.dtype
    if inputs_type != torch.float:
        inputs = inputs.to(torch.float)
    if scale_type != inputs.dtype:
        scale = scale.to(inputs.dtype)
    res = torch.fake_quantize_per_channel_affine(inputs, scale.reshape(-1), zero_point.reshape(-1), 0, quant_min,
                                                 quant_max)
    if inputs_type != res.dtype:
        res = res.to(inputs_type)
    if scale_type != scale.dtype:
        scale = scale.to(scale_type)

    # Reshape back input tensor
    res = res.reshape(inputs_shape).permute(new_axis_list)
    return res


def _fake_quantize_with_dtype_convert(inputs: torch.Tensor, quant_dtype: str) -> torch.Tensor:
    quant_torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(quant_dtype)
    input_origin_type = inputs.dtype
    if input_origin_type != quant_torch_dtype:
        inputs = inputs.to(quant_torch_dtype)
        inputs = inputs.to(input_origin_type)
    return inputs


def fake_quantize_mx(input_tensor: torch.Tensor,
                     scale: torch.Tensor,
                     mx_element_dtype: str,
                     axis: int = -1,
                     group_size: int = 32,
                     round_mode: int = 0,
                     **kwargs: Any) -> torch.Tensor:
    """Fake Quantization Function for OCP MX datatypes

    Args:
        input_tensor (torch.Tensor): Input tensor.
        scale (torch.Tensor): Scaling factor.
        mx_element_dtype (str): Internal element datatype. Choices: fp8_e5m2, fp8_e4m3, fp6_e3m2, fp6_e2m3, fp4.
            Note: MX int8 is not implemented yet.
        axis (int, optional): Quantization axis. Defaults to -1.
        group_size (int, optional): MX group size. Defaults to 32.
        round_mode (int, optional): Rounding mode. Defaults to 0.

    Returns:
        torch.Tensor: Output tensor after QDQ.
    """

    element_dtype = Dtype(mx_element_dtype)

    ebits, mbits, _ = get_dtype_params(element_dtype)

    input_dtype = input_tensor.dtype
    input_tensor = input_tensor.to(torch.float32)
    scale = scale.to(torch.float32)

    shape_list = list(input_tensor.shape)
    shape_list[axis], shape_list[-1] = shape_list[-1], shape_list[axis]
    input_tensor = reshape_to_blocks(input_tensor, group_size, axis)

    # convert input_tensor to different element_dtypes
    if element_dtype == Dtype.int8:
        output_tensor = fake_quantize_int_per_group_affine(inputs=input_tensor,
                                                           scale=scale / 64,
                                                           zero_point=torch.zeros_like(scale),
                                                           axis=-1,
                                                           group_size=group_size,
                                                           quant_min=-127,
                                                           quant_max=127,
                                                           round_mode=round_mode)
    elif element_dtype == Dtype.fp8_e4m3:
        output_tensor = fake_quantize_fp8_e4m3_per_channel_with_scale(inputs=input_tensor, scale=scale, axis=-1)
    elif element_dtype == Dtype.fp8_e5m2:
        output_tensor = fake_quantize_fp8_e5m2_per_channel_with_scale(inputs=input_tensor, scale=scale, axis=-1)
    elif element_dtype in [Dtype.fp4, Dtype.fp6_e3m2, Dtype.fp6_e2m3]:
        # bias mode: ieee_wo_inf_and_nan
        quant_bit_e, quant_bit_m, _ = get_dtype_params(element_dtype)
        max_exp = pow(2.0, quant_bit_e) - 1
        offset_exp = pow(2.0, quant_bit_e - 1) - 1
        quant_max = pow(2.0, max_exp - offset_exp) * (1 + (pow(2.0, quant_bit_m) - 1) / (pow(2.0, quant_bit_m)))

        input_tensor = input_tensor / scale
        output_tensor = kernel_ext.fake_quantize_to_low_precision_fp(input_tensor.contiguous(), ebits, mbits, quant_max,
                                                                     round_mode)
        output_tensor *= scale
    else:
        logger.error(f"unsupported element dtype : {element_dtype}")  # pragma: no cover

    output_tensor = output_tensor.reshape(output_tensor.size(0), -1)
    output_tensor = output_tensor[:, :shape_list[-1]].reshape(shape_list).to(input_dtype)
    return output_tensor.transpose(axis, -1)


def fake_quantize_mx6_mx9(input_tensor: torch.Tensor,
                          scale: torch.Tensor,
                          axis: int = -1,
                          group_size: int = 16,
                          round_mode: int = 0,
                          quant_bit: int = 5,
                          **kwargs: Any) -> torch.Tensor:
    """Fake Quantization Function for Shared Microexponents with Multi-Level Scaling (MX6, MX9)

    Args:
        input_tensor (torch.Tensor): Input tensor.
        scale (torch.Tensor): Scaling factor.
        axis (int, optional): Quantization axis. Defaults to -1.
        group_size (int, optional): MX group size. Defaults to 16.
        round_mode (int, optional): Rounding mode. Defaults to 0.
        quant_bit (int, optional): 5 for mx6, 8 for mx9. Defaults to 5.

    Returns:
        torch.Tensor: Output tensor after QDQ.
    """

    input_dtype = input_tensor.dtype
    max_exp = scale

    shape_list = list(input_tensor.shape)
    shape_list[axis], shape_list[-1] = shape_list[-1], shape_list[axis]
    input_tensor = reshape_to_blocks(input_tensor, group_size, axis)

    t_exp = t_exponent(input_tensor)
    idx2 = max_exp - t_exp >= 1

    # shared prime bit
    number_count_shared_prime_bit = 2
    assert idx2.shape[-1] % number_count_shared_prime_bit == 0
    old_shape = idx2.shape
    target_shape = old_shape[0:-1] + (old_shape[-1] // number_count_shared_prime_bit, number_count_shared_prime_bit)
    idx2 = idx2.reshape(target_shape)
    idx2 = torch.sum(idx2, -1, keepdim=True) == number_count_shared_prime_bit
    repeat_times = [1 for i in range(len(idx2.shape))]
    repeat_times[-1] = number_count_shared_prime_bit
    idx2 = idx2.repeat(repeat_times)
    idx2 = idx2.reshape(old_shape)

    shared_exp = idx2 * (-1) + max_exp
    scale = torch.pow(2.0, shared_exp - quant_bit + 2)

    quant_max = torch.clamp_max(torch.pow(2.0,
                                          max_exp.to(torch.float64) + 1) - scale,
                                torch.finfo(torch.float32).max).to(torch.float32) / scale

    # TODO: support different rounding mode
    output_tensor = torch.round(input_tensor / scale)
    output_tensor = torch.clamp(output_tensor, -quant_max, quant_max) * scale

    output_tensor = output_tensor.reshape(output_tensor.size(0), -1)
    output_tensor = output_tensor[:, :shape_list[-1]].reshape(shape_list).to(input_dtype)
    return output_tensor.transpose(axis, -1)


quant_scope_lib.define(
    "real_quantize(str quant_dtype, Tensor inputs, Tensor scale, Tensor zero_point, int axis, int group_size, float quant_min, float quant_max, int round_mode, str qscheme) -> Tensor"
)


@impl(quant_scope_lib, "real_quantize", "CompositeExplicitAutograd")
def real_quantize(quant_dtype: str, inputs: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor, axis: int,
                  group_size: int, quant_min: float, quant_max: float, round_mode: int, qscheme: str) -> torch.Tensor:
    real_quantizers = {
        Dtype.int4.value: real_quantize_int,
        Dtype.uint4.value: real_quantize_int,
        Dtype.int8.value: real_quantize_int,
        Dtype.uint8.value: real_quantize_int,
        Dtype.fp8_e4m3.value: real_quantize_fp8_e4m3,
        Dtype.fp8_e5m2.value: real_quantize_fp8_e5m2,
        Dtype.bfloat16.value: real_quantize_with_dtype_convert,
        Dtype.float16.value: real_quantize_with_dtype_convert,
    }

    if quant_dtype not in real_quantizers:
        logger.error(f"Unsupported Quant Data Type: {quant_dtype}")  # pragma: no cover

    return real_quantizers[quant_dtype](inputs,
                                        scale=scale,
                                        zero_point=zero_point,
                                        axis=axis,
                                        group_size=group_size,
                                        quant_min=quant_min,
                                        quant_max=quant_max,
                                        round_mode=round_mode,
                                        qscheme=qscheme,
                                        quant_dtype=quant_dtype)


def real_quantize_int(inputs: torch.Tensor,
                      scale: Optional[torch.Tensor] = None,
                      zero_point: Optional[torch.Tensor] = None,
                      axis: Optional[int] = None,
                      group_size: Optional[int] = None,
                      quant_min: Optional[float] = None,
                      quant_max: Optional[float] = None,
                      round_mode: Optional[int] = None,
                      qscheme: Optional[str] = None,
                      quant_dtype: Optional[str] = None,
                      **kwargs: Any) -> torch.Tensor:
    quant_min = int(quant_min)
    quant_max = int(quant_max)
    if qscheme == QSchemeType.per_tensor.value:
        return real_quantize_int_per_tensor_affine(inputs, scale, zero_point, quant_min, quant_max, round_mode)
    elif qscheme == QSchemeType.per_channel.value:
        return real_quantize_int_per_channel_affine(inputs, scale, zero_point, axis, quant_min, quant_max, round_mode)
    elif qscheme == QSchemeType.per_group.value:
        return real_quantize_int_per_group_affine(inputs, scale, zero_point, axis, group_size, quant_min, quant_max,
                                                  round_mode)
    else:
        logger.error(f"Unsupported QuantSchema: {qscheme} for quant_dtype: {quant_dtype}")  # pragma: no cover


def real_quantize_fp8_e4m3(inputs: torch.Tensor,
                           scale: Optional[torch.Tensor] = None,
                           axis: Optional[int] = None,
                           qscheme: Optional[str] = None,
                           quant_dtype: Optional[str] = None,
                           **kwargs: Any) -> torch.Tensor:
    if qscheme == QSchemeType.per_tensor.value:
        return real_quantize_fp8_e4m3_per_tensor_with_scale(inputs, scale)
    elif qscheme == QSchemeType.per_channel.value:
        return real_quantize_fp8_e4m3_per_channel_with_scale(inputs, scale, axis)
    else:
        logger.error(f"Unsupported QuantSchema: {qscheme} for quant_dtype: {quant_dtype}")  # pragma: no cover


def real_quantize_fp8_e5m2(inputs: torch.Tensor,
                           scale: Optional[torch.Tensor] = None,
                           axis: Optional[int] = None,
                           qscheme: Optional[str] = None,
                           quant_dtype: Optional[str] = None,
                           **kwargs: Any) -> torch.Tensor:
    if qscheme == QSchemeType.per_tensor.value:
        return real_quantize_fp8_e5m2_per_tensor_with_scale(inputs, scale)
    elif qscheme == QSchemeType.per_channel.value:
        return real_quantize_fp8_e5m2_per_channel_with_scale(inputs, scale, axis)
    else:
        logger.error(f"Unsupported QuantSchema: {qscheme} for quant_dtype: {quant_dtype}")  # pragma: no cover


def real_quantize_with_dtype_convert(inputs: torch.Tensor,
                                     quant_dtype: Optional[str] = None,
                                     **kwargs: Any) -> torch.Tensor:
    return _real_quantize_with_dtype_convert(inputs, quant_dtype)


def real_quantize_int_per_tensor_affine(inputs: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor,
                                        quant_min: int, quant_max: int, round_mode: int) -> torch.Tensor:
    inputs_type = inputs.dtype
    scale_type = scale.dtype
    if inputs_type != torch.float:
        inputs = inputs.to(torch.float)
    if scale_type != inputs.dtype:
        scale = scale.to(inputs.dtype)

    res = torch.round(inputs / scale + zero_point).clamp_(quant_min, quant_max)

    if inputs.dtype != inputs_type:
        inputs = inputs.to(inputs_type)
    if scale.dtype != scale_type:
        scale = scale.to(scale_type)

    return res.contiguous().to(torch.int)


def real_quantize_int_per_channel_affine(inputs: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor, axis: int,
                                         quant_min: int, quant_max: int, round_mode: int) -> torch.Tensor:
    inputs_type = inputs.dtype
    scale_type = scale.dtype
    if inputs_type != torch.float:
        inputs = inputs.to(torch.float)
    if scale_type != inputs.dtype:
        scale = scale.to(inputs.dtype)

    inputs_transpose = torch.transpose(inputs, axis, -1)
    res = torch.round(inputs_transpose / scale + zero_point).clamp(quant_min, quant_max)
    res = res.transpose(-1, axis)

    if inputs.dtype != inputs_type:
        inputs = inputs.to(inputs_type)
    if scale.dtype != scale_type:
        scale = scale.to(scale_type)

    return res.contiguous().to(torch.int)


def real_quantize_int_per_group_affine(inputs: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor, axis: int,
                                       group_size: int, quant_min: int, quant_max: int,
                                       round_mode: int) -> torch.Tensor:
    inputs_type = inputs.dtype
    scale_type = scale.dtype
    if inputs_type != torch.float:
        inputs = inputs.to(torch.float)
    if scale_type != inputs.dtype:
        scale = scale.to(inputs.dtype)

    inputs_transpose = torch.transpose(inputs, axis, -1)
    scale_transpose = torch.transpose(scale, axis, -1)
    zp_transpose = torch.transpose(zero_point, axis, -1)

    inputs_shape = inputs_transpose.shape
    scale_shape = scale_transpose.shape
    g_size = inputs_shape[-1] // scale_shape[-1]

    inputs_reshape = torch.reshape(inputs_transpose, (-1, inputs_transpose.shape[-1]))
    scale_reshape = torch.reshape(scale_transpose, (-1, scale_transpose.shape[-1]))
    zp_reshape = torch.reshape(zp_transpose, (-1, zp_transpose.shape[-1]))

    quant_dim = inputs_transpose.shape[-1]
    inputs_div = inputs_reshape / scale_reshape[:, torch.arange(quant_dim) //
                                                g_size] + zp_reshape[:, torch.arange(quant_dim) // g_size]
    res = torch.round(inputs_div).clamp(quant_min, quant_max)
    res = res.reshape(inputs_shape).transpose(-1, axis)

    if inputs.dtype != inputs_type:
        inputs = inputs.to(inputs_type)
    if scale.dtype != scale_type:
        scale = scale.to(scale_type)

    return res.contiguous().to(torch.int)


def real_quantize_fp8_per_tensor_with_scale(inputs: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype,
                                            max_value: Number) -> torch.Tensor:
    res = inputs / scale
    res = torch.clamp(res, min=-max_value, max=max_value)
    return res.to(dtype)


real_quantize_fp8_e4m3_per_tensor_with_scale = partial(real_quantize_fp8_per_tensor_with_scale,
                                                       dtype=torch.float8_e4m3fn,
                                                       max_value=448)
real_quantize_fp8_e5m2_per_tensor_with_scale = partial(real_quantize_fp8_per_tensor_with_scale,
                                                       dtype=torch.float8_e5m2,
                                                       max_value=57344)


def real_quantize_fp8_per_channel_with_scale(inputs: torch.Tensor, scale: torch.Tensor, axis: int, dtype: torch.dtype,
                                             max_value: Number) -> torch.Tensor:
    inputs_type = inputs.dtype
    scale = scale.to(inputs_type).to(inputs.device)
    if axis >= 0:
        for k in range(inputs.dim() - axis - 1):
            scale = scale.unsqueeze(-1)
    else:
        for k in range(-1 - axis):
            scale = scale.unsqueeze(-1)
    res = inputs / scale
    res = torch.clamp(res, min=-max_value, max=max_value)
    return res.to(dtype)


real_quantize_fp8_e4m3_per_channel_with_scale = partial(real_quantize_fp8_per_channel_with_scale,
                                                        dtype=torch.float8_e4m3fn,
                                                        max_value=448)
real_quantize_fp8_e5m2_per_channel_with_scale = partial(real_quantize_fp8_per_channel_with_scale,
                                                        dtype=torch.float8_e5m2,
                                                        max_value=57344)


def _real_quantize_with_dtype_convert(inputs: torch.Tensor, quant_dtype: str) -> torch.Tensor:
    quant_torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(quant_dtype)
    input_origin_type = inputs.dtype
    res = inputs
    if input_origin_type != quant_torch_dtype:
        res = res.to(quant_torch_dtype)
    return res


quant_scope_lib.define(
    "dequantize(str quant_dtype, Tensor inputs, Tensor scale, Tensor zero_point, int axis, int group_size, str qscheme) -> Tensor"
)


@impl(quant_scope_lib, "dequantize", "CompositeExplicitAutograd")
def dequantize(quant_dtype: str, inputs: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor, axis: int,
               group_size: int, qscheme: str) -> torch.Tensor:
    dequantizers = {
        Dtype.int4.value: dequantize_int,
        Dtype.uint4.value: dequantize_int,
        Dtype.int8.value: dequantize_int,
        Dtype.uint8.value: dequantize_int,
        Dtype.fp8_e4m3.value: dequantize_fp8,
        Dtype.fp8_e5m2.value: dequantize_fp8,
        Dtype.bfloat16.value: dequantize_with_dtype_convert,
        Dtype.float16.value: dequantize_with_dtype_convert,
    }

    if quant_dtype not in dequantizers:
        logger.error(f"Unsupported Quant Data Type: {quant_dtype}")  # pragma: no cover

    return dequantizers[quant_dtype](inputs,
                                     scale=scale,
                                     zero_point=zero_point,
                                     axis=axis,
                                     group_size=group_size,
                                     qscheme=qscheme,
                                     quant_dtype=quant_dtype)


def dequantize_int(inputs: torch.Tensor,
                   scale: Optional[torch.Tensor] = None,
                   zero_point: Optional[torch.Tensor] = None,
                   axis: Optional[int] = None,
                   group_size: Optional[int] = None,
                   qscheme: Optional[str] = None,
                   quant_dtype: Optional[str] = None,
                   **kwargs: Any) -> torch.Tensor:
    if qscheme == QSchemeType.per_tensor.value:
        return dequantize_int_per_tensor_affine(inputs, scale, zero_point)
    elif qscheme == QSchemeType.per_channel.value:
        return dequantize_int_per_channel_affine(inputs, scale, zero_point, axis)
    elif qscheme == QSchemeType.per_group.value:
        return dequantize_int_per_group_affine(inputs, scale, zero_point, axis, group_size)
    else:
        logger.error(f"Unsupported QuantSchema: {qscheme} for quant_dtype: {quant_dtype}")  # pragma: no cover


def dequantize_fp8(inputs: torch.Tensor,
                   scale: Optional[torch.Tensor] = None,
                   axis: Optional[int] = None,
                   qscheme: Optional[str] = None,
                   quant_dtype: Optional[str] = None,
                   **kwargs: Any) -> torch.Tensor:
    if qscheme == QSchemeType.per_tensor.value:
        return dequantize_fp8_per_tensor_with_scale(inputs, scale)
    elif qscheme == QSchemeType.per_channel.value:
        return dequantize_fp8_per_channel_with_scale(inputs, scale, axis)
    else:
        logger.error(f"Unsupported QuantSchema: {qscheme} for quant_dtype: {quant_dtype}")  # pragma: no cover


def dequantize_with_dtype_convert(inputs: torch.Tensor,
                                  quant_dtype: Optional[str] = None,
                                  **kwargs: Any) -> torch.Tensor:
    return _dequantize_with_dtype_convert(inputs, quant_dtype)


def dequantize_int_per_tensor_affine(inputs: torch.Tensor, scale: torch.Tensor,
                                     zero_point: torch.Tensor) -> torch.Tensor:
    scale_type = scale.dtype
    if scale_type != torch.float:
        scale = scale.to(torch.float)

    res = (inputs - zero_point).to(torch.float) * scale

    if scale.dtype != scale_type:
        scale = scale.to(scale_type)

    return res.contiguous()


def dequantize_int_per_channel_affine(inputs: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor,
                                      axis: int) -> torch.Tensor:
    scale_type = scale.dtype
    if scale_type != torch.float:
        scale = scale.to(torch.float)

    inputs_transpose = torch.transpose(inputs, axis, -1)
    res = (inputs_transpose.to(torch.float) - zero_point) * scale
    res = res.transpose(-1, axis)

    if scale.dtype != scale_type:
        scale = scale.to(scale_type)

    return res.contiguous()


def dequantize_int_per_group_affine(inputs: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor, axis: int,
                                    group_size: int) -> torch.Tensor:
    scale_type = scale.dtype
    if scale_type != torch.float:
        scale = scale.to(torch.float)

    inputs_transpose = torch.transpose(inputs, axis, -1)
    scale_transpose = torch.transpose(scale, axis, -1)
    zp_transpose = torch.transpose(zero_point, axis, -1)

    inputs_shape = inputs_transpose.shape

    inputs_reshape = torch.reshape(inputs_transpose, (-1, inputs_transpose.shape[-1]))
    scale_reshape = torch.reshape(scale_transpose, (-1, scale_transpose.shape[-1]))
    zp_reshape = torch.reshape(zp_transpose, (-1, zp_transpose.shape[-1]))

    quant_dim = inputs_transpose.shape[-1]
    dequantized = (inputs_reshape.to(torch.float) - zp_reshape[:, torch.arange(quant_dim) // group_size]
                   ) * scale_reshape[:, torch.arange(quant_dim) // group_size]

    res = dequantized.reshape(inputs_shape).transpose(-1, axis)

    if scale.dtype != scale_type:
        scale = scale.to(scale_type)

    return res.contiguous()


def dequantize_fp8_per_tensor_with_scale(inputs: torch.Tensor, scale: float) -> torch.Tensor:
    return (inputs.to(torch.float32) * scale).contiguous()


def dequantize_fp8_per_channel_with_scale(inputs: torch.Tensor, scale: torch.Tensor, axis: int) -> torch.Tensor:
    if axis >= 0:
        for k in range(inputs.dim() - axis - 1):
            scale = scale.unsqueeze(-1)
    else:
        for k in range(-1 - axis):
            scale = scale.unsqueeze(-1)
    res = inputs.to(torch.float32) * scale.to(torch.float32)
    return res.contiguous()


def _dequantize_with_dtype_convert(inputs: torch.Tensor, quant_dtype: str) -> torch.Tensor:
    return inputs
