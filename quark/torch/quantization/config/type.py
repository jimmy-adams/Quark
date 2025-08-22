#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from enum import Enum, auto
from typing import Dict

import torch


class QSchemeType(Enum):
    """
    The quantization schemes applicable to tensors within a model.

    - `per_tensor`: Quantization is applied uniformly across the entire tensor.
    - `per_channel`: Quantization parameters differ across channels of the tensor.
    - `per_group`: Quantization parameters differ across defined groups of weight tensor elements.

    """

    per_tensor = "per_tensor"
    per_channel = "per_channel"
    per_group = "per_group"


class ZeroPointType(Enum):
    """
    The zero point Dtype used for zero point.

    - 'int32': int zero point
    - 'float32': float zero point
    """

    int32 = "int32"
    float32 = "float32"


class Dtype(Enum):
    """
    The data types used for quantization of tensors.

    - `int8`: Signed 8-bit integer, range from -128 to 127.
    - `uint8`: Unsigned 8-bit integer, range from 0 to 255.
    - `int16`: Signed 16-bit integer, range from -2**15(-32768) to 2**15 - 1(32767).
    - `uint16`: USigned 16-bit integer, range from 0 to 65535.
    - `int32`: Signed 32-bit integer, range from -2**31 to 2**31 - 1.
    - `int4`: Signed 4-bit integer, range from -8 to 7.
    - `uint4`: Unsigned 4-bit integer, range from 0 to 15.
    - `int3`: Signed 3-bit integer, range from -4 to 3.
    - `int2`: Signed 2-bit integer, range from -2 to 1.
    - `bfloat16`: Bfloat16 format.
    - `float16`: Standard 16-bit floating point format.
    - `fp8_e4m3`: FP8 format with 4 exponent bits and 3 bits of mantissa.
    - `fp8_e5m2`: FP8 format with 5 exponent bits and 2 bits of mantissa.
    - `fp6_e3m2`: FP6 format with 3 exponent bits and 2 bits of mantissa.
    - `fp6_e2m3`: FP6 format with 2 exponent bits and 3 bits of mantissa.
    - `fp4`: FP4 format.
    - `mx`: MX format 8 bit shared exponent with specific element data types.
    - `mx6`, `mx9`: Block data representation with multi-level ultra-fine scaling factors.

    """

    int8 = "int8"
    uint8 = "uint8"
    uint16 = "uint16"
    int16 = "int16"
    int32 = "int32"
    int4 = "int4"
    uint4 = "uint4"
    int3 = "int3"
    int2 = "int2"
    bfloat16 = "bfloat16"
    float16 = "float16"
    fp8_e5m2 = "fp8_e5m2"
    fp8_e4m3 = "fp8_e4m3"
    fp6_e3m2 = "fp6_e3m2"
    fp6_e2m3 = "fp6_e2m3"
    fp4 = "fp4"
    mx = "mx"
    mx6 = "mx6"
    mx9 = "mx9"
    bfp16 = "bfp16"

    @staticmethod
    def from_torch_dtype(torch_dtype: torch.dtype) -> "Dtype":
        if torch_dtype in TORCH_TO_DTYPE_MAP:
            return TORCH_TO_DTYPE_MAP[torch_dtype]
        else:
            raise ValueError(f"The torch dtype {torch_dtype} does not correspond to a dtype in quark.")

    @staticmethod
    def from_str(s: str) -> "Dtype":
        assert s is not None, "String dtype is None"
        s = s.lower()
        if hasattr(Dtype, s):
            return getattr(Dtype, s)  # type: ignore
        else:
            raise ValueError("Undefined dtype", s)

    def to_bitwidth(self) -> int:  # pragma: no cover
        try:
            return DTYPE_TO_BITWIDTH[self.value]
        except KeyError:
            raise ValueError(f"Unknown bitwidth for dtype: {self.value}")

    def to_torch_packed_dtype(self) -> torch.dtype:  # pragma: no cover
        if self.value in UNSUPPORTED_TYPES:
            raise NotImplementedError(
                f"Serialization of {self.value} models is not yet supported in Quark. Please open an issue."
            )
        try:
            return DTYPE_TO_PACKED_DTYPE[self.value]
        except KeyError:
            raise ValueError(f"Unknown Dtype: {self.value}")


DTYPE_TO_BITWIDTH: dict[str, int] = {
    "int2": 2,
    "int3": 3,
    "int4": 4,
    "uint4": 4,
    "fp4": 4,
    "fp6_e3m2": 6,
    "fp6_e2m3": 6,
    "mx6": 6,
    "int8": 8,
    "uint8": 8,
    "fp8_e4m3": 8,
    "fp8_e5m2": 8,
    "mx": 8,
    "mx9": 9,
    "int16": 16,
    "uint16": 16,
    "bfloat16": 16,
    "float16": 16,
    "bfp16": 16,
    "int32": 32,
}

DTYPE_TO_PACKED_DTYPE: dict[str, torch.dtype] = {
    "int8": torch.int8,
    "uint8": torch.uint8,
    "int3": torch.uint8,
    "fp4": torch.uint8,
    "fp6_e3m2": torch.uint8,
    "fp6_e2m3": torch.uint8,
    "int16": torch.int16,
    "uint16": torch.int16,
    "int32": torch.int32,
    "int4": torch.int32,
    "uint4": torch.int32,
    "int2": torch.int32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "fp8_e4m3": torch.float8_e4m3fn,
    "fp8_e5m2": torch.float8_e5m2,
}

TORCH_TO_DTYPE_MAP: dict[torch.dtype, Dtype] = {
    torch.int32: Dtype.int32,
    torch.int16: Dtype.int16,
    torch.uint16: Dtype.uint16,
    torch.int8: Dtype.int8,
    torch.uint8: Dtype.uint8,
    torch.bfloat16: Dtype.bfloat16,
    torch.float16: Dtype.float16,
    torch.float8_e4m3fn: Dtype.fp8_e4m3,
    torch.float8_e5m2: Dtype.fp8_e5m2,
}

UNSUPPORTED_TYPES = frozenset(["mx", "mx6", "mx9", "bfp16"])

ALL_DATA_TYPES = list(Dtype.__members__.values())


class ScaleType(Enum):
    """
    The types of scales used in quantization.

    - `float`: Scale values are floating-point numbers. They use the same floating point dtype as the original model dtype.
    - `pof2`: Scale values are powers of two.
    - `float32`: Scale values are float32 numbers.
    - `float16`: Scale values are float16 numbers.
    - `bfloat16`: Scale values are bfloat16 numbers.
    """

    float = "float"
    pof2 = "pof2"
    float32 = "float32"
    float16 = "float16"
    bfloat16 = "bfloat16"

    def to_torch_dtype(self) -> torch.dtype:
        if self.value == "float16":
            return torch.float16
        elif self.value == "bfloat16":
            return torch.bfloat16
        elif self.value == "float32":
            return torch.float32
        else:
            raise ValueError(
                "ScaleType.float and ScaleType.pof2 could be implemented with various torch dtype. The method `ScaleType.to_torch_dtype` should not be called with these values."
            )


class RoundType(Enum):
    """
    The rounding methods used during quantization.

    - `round`: Rounds.
    - `floor`: Floors towards the nearest even number.
    - `half_even`: Rounds towards the nearest even number.

    """

    round = 2
    floor = 3
    half_even = 8


class DeviceType(Enum):
    """
    The target devices for model deployment and optimization.

    - `CPU`: CPU.
    - `IPU`: IPU.
    """

    CPU = "cpu"
    IPU = "ipu"


class QuantizationMode(Enum):
    """
    Different quantization modes.

    - `eager_mode`: The eager mode based on PyTorch in-place operator replacement.
    - `fx_graph_mode`: The graph mode based on torch.fx.
    """

    eager_mode = auto()
    fx_graph_mode = auto()


class TQTThresholdInitMeth(Enum):
    """
    The method of threshold initialization of TQT algorithm in QAT. See Table 2 in https://arxiv.org/pdf/1903.08066.pdf

    - `_3SD`: The method of threshold initialization with std and 3 as hyperparameters.
    - `_LL_J`: The method of threshold initialization in the Algorithm 1 of paper "Quantizing Convolutional Neural Networks for Low-Power High-Throughput Inference Engines" - Sean Settle et al. https://arxiv.org/pdf/1805.07941.pdf
    """

    _3SD = "_3sd"
    _KL_J = "_kl_j"
