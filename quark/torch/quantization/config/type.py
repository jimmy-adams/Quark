#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from enum import Enum, auto


class QSchemeType(Enum):
    per_tensor = auto(),
    per_channel = auto(),
    per_group = auto()


class Dtype(Enum):
    int8 = auto(),  # Signed 8-bit integer, min_value=-128, max_value=127
    int4 = auto(),  # Signed 4-bit integer, min_value=-8, max_value=7
    uint4 = auto(),  # Unsigned 4-bit integer, min_value=0, max_value=15
    fp8_e4m3 = auto(),
    bfloat16 = auto(),
    float16 = auto()


class ScaleType(Enum):
    float = auto(),
    pof2 = auto()


class RoundType(Enum):
    half_even = 8


class DeviceType(Enum):
    CPU = "cpu"
    IPU = "ipu"
