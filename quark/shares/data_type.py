#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Quark Quantization Data Types"""

from typing import Any, Optional, Union

import numpy as np
import torch
from onnx import TensorProto
from onnxruntime.quantization.quant_utils import QuantType

from quark.onnx.quant_utils import ExtendedQuantType


class DataType:
    """
    Base class for representing a quantization data type.

    Attributes:
        bitwidth (int): Number of bits used to represent the value.
        numpy_dtype (Optional[np.dtype]): Corresponding NumPy data type.
        torch_packed_dtype (torch.dtype): Corresponding PyTorch tensor data type.
        onnx_proto_dtype (TensorProto): Corresponding ONNX TensorProto data type.
        min_value (Union[float, int]): Minimum representable value.
        max_value (Union[float, int]): Maximum representable value.
        map_onnx_format (Union[ExtendedQuantType, QuantType]): Mapping to ONNX Runtime quantization type.
    """

    bitwidth: int
    numpy_dtype: np.dtype[Any] | None
    torch_packed_dtype: torch.dtype
    onnx_proto_dtype: Any
    min_value: Union[float, int]
    max_value: Union[float, int]
    map_onnx_format: Union[ExtendedQuantType, QuantType]


class Int4(DataType):
    """Signed 4-bit integer quantization data type."""

    bitwidth = 4
    onnx_proto_dtype: TensorProto.INT4  # type: ignore
    min_value = -8
    max_value = 7
    map_onnx_format = ExtendedQuantType.QInt4


class UInt4(DataType):
    """Unsigned 4-bit integer quantization data type."""

    bitwidth = 4
    onnx_proto_dtype = TensorProto.UINT4
    min_value = 0
    max_value = 15
    map_onnx_format = ExtendedQuantType.QUInt4


class Int8(DataType):
    """Signed 8-bit integer quantization data type."""

    bitwidth = 8
    numpy_dtype = np.dtype("int8")
    torch_packed_dtype = torch.int8
    onnx_proto_dtype = TensorProto.INT8
    min_value = -128
    max_value = 127
    map_onnx_format = QuantType.QInt8


class UInt8(DataType):
    """Unsigned 8-bit integer quantization data type."""

    bitwidth = 8
    numpy_dtype = np.dtype("uint8")
    torch_packed_dtype = torch.uint8
    onnx_proto_dtype = TensorProto.UINT8
    min_value = 0
    max_value = 255
    map_onnx_format = QuantType.QUInt8


class Int16(DataType):
    """Signed 16-bit integer quantization data type."""

    bitwidth = 16
    numpy_dtype = np.dtype("int16")
    torch_packed_dtype = torch.int16
    onnx_proto_dtype = TensorProto.INT16
    min_value = -32768
    max_value = 32767
    map_onnx_format = ExtendedQuantType.QInt16


class UInt16(DataType):
    """Unsigned 16-bit integer quantization data type."""

    bitwidth = 16
    numpy_dtype = np.dtype("uint16")
    torch_packed_dtype = torch.uint16
    onnx_proto_dtype = TensorProto.UINT16
    min_value = 0
    max_value = 65535
    map_onnx_format = ExtendedQuantType.QUInt16


class Int32(DataType):
    """Signed 32-bit integer quantization data type."""

    bitwidth = 32
    numpy_dtype = np.dtype("int32")
    torch_packed_dtype = torch.int32
    onnx_proto_dtype = TensorProto.INT32
    min_value = -(2**31)
    max_value = 2**31 - 1
    map_onnx_format = ExtendedQuantType.QInt32


class UInt32(DataType):
    """Unsigned 32-bit integer quantization data type."""

    bitwidth = 32
    numpy_dtype = np.dtype("uint32")
    torch_packed_dtype = torch.uint32
    onnx_proto_dtype = TensorProto.UINT32
    min_value = 0
    max_value = 2**32 - 1
    map_onnx_format = ExtendedQuantType.QUInt32


class Float16(DataType):
    """16-bit floating point quantization data type."""

    bitwidth = 16
    numpy_dtype = np.dtype("float16")
    torch_packed_dtype = torch.float16
    onnx_proto_dtype = TensorProto.FLOAT16
    map_onnx_format = ExtendedQuantType.QFloat16


class BFloat16(DataType):
    """16-bit Brain Floating Point quantization data type."""

    bitwidth = 16
    numpy_dtype = np.dtype("float16")
    torch_packed_dtype = torch.bfloat16
    onnx_proto_dtype = TensorProto.BFLOAT16
    map_onnx_format = ExtendedQuantType.QBFloat16


class BFP16(DataType):
    """Block Floating Point data type."""

    bitwidth = 16
    onnx_proto_dtype = TensorProto.UNDEFINED
    map_onnx_format = ExtendedQuantType.QBFP


class MX(DataType):
    """Microscaling data type."""

    onnx_proto_dtype = TensorProto.UNDEFINED
    map_onnx_format = ExtendedQuantType.QMX


class Int2(DataType):
    """Signed 2-bit integer quantization data type."""

    bitwidth = 2
    min_value = -2
    max_value = 1


class Int3(DataType):
    """Signed 3-bit integer quantization data type."""

    bitwidth = 3
    min_value = -4
    max_value = 3


class FP8_E5M2(DataType):
    """8-bit floating point with E5M2 format."""

    bitwidth = 8
    torch_packed_dtype = torch.float8_e5m2
    onnx_proto_dtype = TensorProto.FLOAT8E5M2
    min_value = -57344.0
    max_value = 57344.0


class FP8_E4M3(DataType):
    """8-bit floating point with E4M3 format."""

    bitwidth = 8
    torch_packed_dtype = torch.float8_e4m3fn
    onnx_proto_dtype = TensorProto.FLOAT8E4M3FN
    min_value = -448.0
    max_value = 448.0


class FP6_E3M2(DataType):
    """6-bit floating point with E3M2 format."""

    bitwidth = 6
    min_value = -28.0
    max_value = 28.0


class FP6_E2M3(DataType):
    """6-bit floating point with E2M3 format."""

    bitwidth = 6
    min_value = -7.5
    max_value = 7.5


class FP4(DataType):
    """4-bit floating point quantization data type."""

    bitwidth = 4
    min_value = -6.0
    max_value = 6.0


class MX6(DataType):
    """6-bit microscaling data type."""

    bitwidth = 6


class MX9(DataType):
    """9-bit microscaling data type."""

    bitwidth = 9
