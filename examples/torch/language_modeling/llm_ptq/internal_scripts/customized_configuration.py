#
# Copyright (C) 2023 - 2025 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import argparse
import copy
import os
import sys
from pathlib import Path

from quark.shares.utils.log import ScreenLogger
from quark.torch.quantization import (
    Bfloat16Spec,
    BFP16Spec,
    Float16Spec,
    FP4PerGroupSpec,
    FP6E2M3PerGroupSpec,
    FP6E3M2PerGroupSpec,
    FP8E4M3PerChannelSpec,
    FP8E4M3PerGroupSpec,
    FP8E4M3PerTensorSpec,
    FP8E5M2PerGroupSpec,
    Int2PerGroupSpec,
    Int3PerChannelSpec,
    Int3PerGroupSpec,
    Int4PerChannelSpec,
    Int4PerGroupSpec,
    Int4PerTensorSpec,
    Int8PerChannelSpec,
    Int8PerGroupSpec,
    Int8PerTensorSpec,
    MX6Spec,
    OCP_MXFP4DiffsSpec,
    OCP_MXFP4Spec,
    OCP_MXFP6E2M3Spec,
    OCP_MXFP6E3M2Spec,
    OCP_MXFP8E4M3Spec,
    OCP_MXFP8E5M2Spec,
    OCP_MXINT8Spec,
    QLayerConfig,
    ScaleQuantSpec,
    Uint4PerChannelSpec,
    Uint4PerGroupSpec,
    Uint8PerGroupSpec,
    Uint8PerTensorSpec,
)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from model_preparation import (
    MODEL_NAME_EXCLUDE_LAYERS_MAP,
    MODEL_NAME_KV_LAYERS_MAP,
    MODEL_NAME_Q_LAYERS_MAP,
    MOE_MODEL_NAME_EXPERTS_LAYERS_MAP,
)

from quark.torch.quantization import (
    AutoSmoothQuantConfig,
    AWQConfig,
    ProgressiveSpec,
    QConfig,
    load_quant_algo_config_from_file,
)

logger = ScreenLogger(__name__)


DEPRECATED_QUANT_SCHEME = {
    "w_mx_fp4_a_mx_fp4_sym": "w_mxfp4_a_mxfp4",
    "w_mx_fp6_e3m2_sym": "w_mxfp6_e3m2",
    "w_mx_fp6_e2m3_sym": "w_mxfp6_e2m3",
    "w_mx_int8_per_group_sym": "w_mxint8",
    "w_mxfp4_a_mxfp4_sym": "w_mxfp4_a_mxfp4",
    "w_mx_fp6_e2m3_a_mx_fp6_e2m3": "w_mxfp6_e2m3_a_mxfp6_e2m3",
    "w_mx_fp6_e3m2_a_mx_fp6_e3m2": "w_mxfp6_e3m2_a_mxfp6_e3m2",
    "w_mx_fp4_a_mx_fp6_sym": "w_mxfp4_a_mxfp6_e2m3",
    "w_mx_fp8_a_mx_fp8": "w_mxfp8_a_mxfp8",
}

OCP_MX_QUANT_SCHEME = [
    "w_mx6",
    "w_mx6_a_mx6",
    "w_mxfp4",
    "w_mxfp4_a_mxfp4",
    "w_mxfp4_a_mxfp6_e3m2",
    "w_mxfp4_a_mxfp6_e2m3",
    "w_mxfp4_a_mxfp8",
    "w_mxfp4_a_fp8_per_tensor",
    "w_mxfp4_diffs",
    "w_mxfp6_e2m3_a_mxfp6_e2m3",
    "w_mxfp6_e2m3",
    "w_mxfp6_e3m2_a_mxfp6_e3m2",
    "w_mxfp6_e3m2",
    "w_mxfp8",
    "w_mxfp8_a_mxfp8",
    "w_mxint8",
    "w_mxint8_a_mxint8",
    "mx_fp8_dynamic",
]


SUPPORTED_QUANT_SCHEME = (
    [
        "no_quant",  # This scheme is useful to test some pre-processing methods, that should not impact the model quality before quantization (rotation, smoothquant, etc.)
        "w_bfp16",
        "w_bfp16_a_bfp16",
        "w_bfp16_per_group_sym",
        "w_fp4_a_fp4_scale_fp8",
        "w_fp4_per_group",
        "w_fp4_per_group_a_fp4_per_group",
        "w_fp4_per_group_a_fp8_e4m3_per_group",
        "w_fp4_scale_fp8",
        "w_fp6_e2m3_per_group_a_fp6_e2m3_per_group",
        "w_fp6_e3m2_per_group_a_fp6_e3m2_per_group",
        "w_fp8_a_fp8",
        "w_fp8_a_fp8_o_fp8",
        "w_fp8_per_channel_sym",
        "w_fp8_per_channel_static_a_fp8_per_token_dynamic",
        "w_int2_per_group_asym",
        "w_int3_per_group_asym",
        "w_int3_per_channel_asym",
        "w_int4_per_channel_asym",
        "w_int4_per_channel_sym",
        "w_int4_per_group_asym",
        "w_int4_per_group_sym",
        "w_int8_a_int8_per_tensor_sym",
        "w_int8_a_int8_per_tensor_sym_dynamic",
        "w_int8_a_int8_per_token_dynamic",
        "w_int8_per_channel_a_int8_per_tensor_sym",
        "w_int8_per_channel_a_int8_per_tensor_sym_dynamic",
        "w_int8_per_group_sym",
        "w_int8_per_tensor_mse",
        "w_int8_per_tensor_percentile",
        "w_int8_per_tensor_sym",
        "w_uint4_a_bfloat16_per_group_asym",
        "w_uint4_a_uint4_per_channel",
        "w_uint4_per_token_a_uint4_per_channel",
        "w_uint4_per_channel_a_int8_per_tensor",
        "w_uint4_per_channel_asym",
        "w_uint4_per_channel_sym",
        "w_uint4_per_group_a_int8_per_tensor",
        "w_uint4_per_group_asym",
        "w_uint4_per_group_sym",
        "w_uint4_per_token_a_int8_per_channel",
        "w_uint8_a_uint8_per_tensor_asym",
        "w_uint8_per_group_asym",
        "w_uint8_per_tensor_mse",
        "w_uint8_per_tensor_percentile",
        "w_fp8_per_tensor_sym_a_fp8_per_tensor_sym_dynamic",
    ]
    + OCP_MX_QUANT_SCHEME
    + list(DEPRECATED_QUANT_SCHEME.keys())
)

FLOAT16_SPEC = Float16Spec().to_quantization_spec()

BFLOAT16_SPEC = Bfloat16Spec().to_quantization_spec()

FP8_PER_TENSOR_SPEC = FP8E4M3PerTensorSpec(observer_method="min_max", is_dynamic=False).to_quantization_spec()

FP8_PER_TENSOR_SPEC_DYNAMIC = FP8E4M3PerTensorSpec(observer_method="min_max", is_dynamic=True).to_quantization_spec()

FP8_PER_CHANNEL_SPEC = FP8E4M3PerChannelSpec(is_dynamic=False, ch_axis=0).to_quantization_spec()

FP8_PER_TOKEN_DYNAMIC_SPEC = FP8E4M3PerChannelSpec(is_dynamic=True, ch_axis=1).to_quantization_spec()

INT4_PER_TENSOR_SPEC = Int4PerTensorSpec(
    observer_method="min_max", symmetric=True, scale_type="float", round_method="half_even", is_dynamic=False
).to_quantization_spec()


INT8_PER_CHANNEL_SPEC = Int8PerChannelSpec(
    symmetric=True, scale_type="float", round_method="half_even", ch_axis=0, is_dynamic=False
).to_quantization_spec()


def UINT4_PER_GROUP_ASYM_SPEC(group_size: int):
    return Uint4PerGroupSpec(
        scale_type="float", ch_axis=1, is_dynamic=False, group_size=group_size
    ).to_quantization_spec()


INT8_PER_TENSOR_SPEC = Int8PerTensorSpec(
    observer_method="min_max", symmetric=True, scale_type="float", round_method="half_even", is_dynamic=False
).to_quantization_spec()

UINT8_PER_TENSOR_ASPEC = Uint8PerTensorSpec(
    observer_method="min_max", symmetric=False, scale_type="float", round_method="half_even", is_dynamic=False
).to_quantization_spec()

INT8_PER_TOKEN_DYNAMIC_SPEC = Int8PerChannelSpec(
    symmetric=True, scale_type="float", round_method="half_even", ch_axis=1, is_dynamic=True
).to_quantization_spec()

INT8_PER_TENSOR_DYNAMIC_SPEC = Int8PerTensorSpec(
    observer_method="min_max", symmetric=True, scale_type="float", round_method="half_even", is_dynamic=True
).to_quantization_spec()


def INT8_PER_GROUP_SYM_SPEC(group_size: int):
    return Int8PerGroupSpec(
        symmetric=True, scale_type="float", round_method="half_even", ch_axis=1, is_dynamic=False, group_size=group_size
    ).to_quantization_spec()


def UINT8_PER_GROUP_ASYM_SPEC(group_size: int):
    return Uint8PerGroupSpec(
        symmetric=False,
        scale_type="float",
        round_method="half_even",
        ch_axis=1,
        is_dynamic=False,
        group_size=group_size,
    ).to_quantization_spec()


OCP_MXFP8_STATIC_SPEC = OCP_MXFP8E4M3Spec(ch_axis=-1, is_dynamic=False).to_quantization_spec()

OCP_MXFP8_DYNAMIC_SPEC = OCP_MXFP8E4M3Spec(ch_axis=-1, is_dynamic=True).to_quantization_spec()

W_BFP16_SPEC = BFP16Spec(ch_axis=-1).to_quantization_spec()

A_BFP16_SPEC = BFP16Spec(ch_axis=-1).to_quantization_spec()

W_MX6_SPEC = MX6Spec(ch_axis=-1, block_size=32).to_quantization_spec()

A_MX6_SPEC = MX6Spec(ch_axis=-1, block_size=32).to_quantization_spec()

# Data type spec for testing, not applied on the specific backend
UINT8_PER_TENSOR_SPEC = Uint8PerTensorSpec(
    observer_method="min_max", symmetric=True, scale_type="float", round_method="half_even", is_dynamic=False
).to_quantization_spec()

FP8_PER_CHANNEL_SPEC = FP8E4M3PerChannelSpec(is_dynamic=False, ch_axis=0).to_quantization_spec()

INT4_PER_CHANNEL_ASYM_SPEC = Int4PerChannelSpec(
    symmetric=False, scale_type="float", round_method="half_even", ch_axis=0, is_dynamic=False
).to_quantization_spec()


def INT4_PER_GROUP_ASYM_SPEC(group_size: int):
    return Int4PerGroupSpec(
        scale_type="float", ch_axis=1, is_dynamic=False, group_size=group_size
    ).to_quantization_spec()


def UINT4_PER_GROUP_SYM_SPEC(group_size: int):
    return Uint4PerGroupSpec(
        scale_type="float", ch_axis=1, is_dynamic=False, group_size=group_size
    ).to_quantization_spec()


UINT4_PER_CHANNEL_SYM_SPEC = Uint4PerChannelSpec(
    symmetric=True, scale_type="float", round_method="half_even", ch_axis=0, is_dynamic=False
).to_quantization_spec()

UINT4_PER_CHANNEL_ASYM_SPEC = Uint4PerChannelSpec(
    symmetric=False, scale_type="float", round_method="half_even", ch_axis=0, is_dynamic=False
).to_quantization_spec()

UINT4_PER_TOKEN_ASYM_DYNAMIC_SPEC = Uint4PerChannelSpec(
    symmetric=False, scale_type="float", round_method="half_even", ch_axis=1, is_dynamic=True
).to_quantization_spec()

UINT4_PER_CHANNEL_ASYM_DYNAMIC_SPEC = Uint4PerChannelSpec(
    symmetric=False, scale_type="float", round_method="half_even", ch_axis=0, is_dynamic=True
).to_quantization_spec()

INT8_PER_TENSOR_PERCENTILE_SPEC = Int8PerTensorSpec(
    observer_method="percentile", symmetric=True, scale_type="float", round_method="half_even", is_dynamic=False
).to_quantization_spec()

INT8_PER_TENSOR_MSE_SPEC = Int8PerTensorSpec(
    observer_method="MSE", symmetric=True, scale_type="float", round_method="half_even", is_dynamic=False
).to_quantization_spec()

UINT8_PER_TENSOR_PERCENTILE_SPEC = Uint8PerTensorSpec(
    observer_method="percentile", symmetric=True, scale_type="float", round_method="half_even", is_dynamic=False
).to_quantization_spec()

UINT8_PER_TENSOR_MSE_SPEC = Uint8PerTensorSpec(
    observer_method="MSE", symmetric=True, scale_type="float", round_method="half_even", is_dynamic=False
).to_quantization_spec()

FP4_PER_GROUP_SYM_STATIC_GS16_SPEC = FP4PerGroupSpec(
    ch_axis=-1, group_size=16, is_dynamic=False, scale_format="e8m0", scale_calculation_mode="even"
).to_quantization_spec()

FP4_PER_GROUP_SYM_DYNAMIC_GS16_SPEC = FP4PerGroupSpec(
    ch_axis=-1, group_size=16, is_dynamic=True, scale_format="e8m0", scale_calculation_mode="even"
).to_quantization_spec()

OCP_MX_SEPARATED_FP4_PER_GROUP_DIFFS_SPEC = OCP_MXFP4DiffsSpec(ch_axis=-1, is_dynamic=False).to_quantization_spec()

# Two stage configurations
# This configuration specifies that the first stage is a per-group FP4 quantization, and the second stage is a per-tensor FP8 quantization.
# The first stage is used to quantize the input tensor, and the second stage is used to quantize the scale of the first stage.
FP4_PER_GROUP_FP8_PER_TENSOR_SCALE_SPEC = ScaleQuantSpec(
    first_stage=FP4PerGroupSpec(ch_axis=-1, group_size=16, is_dynamic=False),
    second_stage=FP8E4M3PerTensorSpec(observer_method="min_max", is_dynamic=False),
).to_quantization_spec()

FP4_PER_GROUP_FP8_PER_TENSOR_SCALE_SPEC_DYNAMIC = ScaleQuantSpec(
    first_stage=FP4PerGroupSpec(ch_axis=-1, group_size=16, is_dynamic=True),
    second_stage=FP8E4M3PerTensorSpec(observer_method="min_max", is_dynamic=True),
).to_quantization_spec()


def OCP_MXFP6_E2M3_SPEC(scale_calculation_mode="even", is_dynamic=True):
    return OCP_MXFP6E2M3Spec(
        ch_axis=-1, scale_calculation_mode=scale_calculation_mode, is_dynamic=is_dynamic
    ).to_quantization_spec()


def OCP_MXFP6_E3M2_SPEC(scale_calculation_mode="even", is_dynamic=True):
    return OCP_MXFP6E3M2Spec(
        ch_axis=-1, scale_calculation_mode=scale_calculation_mode, is_dynamic=is_dynamic
    ).to_quantization_spec()


def OCP_MXFP4_SPEC(scale_calculation_mode="even", is_dynamic=True):
    return OCP_MXFP4Spec(
        ch_axis=-1, is_dynamic=is_dynamic, scale_calculation_mode=scale_calculation_mode
    ).to_quantization_spec()


def OCP_MXFP8_E4M3_SPEC(scale_calculation_mode="even", is_dynamic=True):
    return OCP_MXFP8E4M3Spec(
        ch_axis=-1, scale_calculation_mode=scale_calculation_mode, is_dynamic=is_dynamic
    ).to_quantization_spec()


def OCP_MXFP8_E5M2_SPEC(scale_calculation_mode="even", is_dynamic=True):
    return OCP_MXFP8E5M2Spec(
        ch_axis=-1, scale_calculation_mode=scale_calculation_mode, is_dynamic=is_dynamic
    ).to_quantization_spec()


def OCP_MXINT8_SPEC(scale_calculation_mode="even", is_dynamic=True):
    return OCP_MXINT8Spec(
        ch_axis=-1, scale_calculation_mode=scale_calculation_mode, is_dynamic=is_dynamic
    ).to_quantization_spec()


# FP per-group config
def FP8_E4M3_PER_GROUP_SYM_SPEC(group_size, scale_format="e8m0", scale_calculation_mode="even", is_dynamic=True):
    return FP8E4M3PerGroupSpec(
        ch_axis=-1,
        group_size=group_size,
        scale_format=scale_format,
        scale_calculation_mode=scale_calculation_mode,
        is_dynamic=is_dynamic,
    ).to_quantization_spec()


def FP8_E5M2_PER_GROUP_SYM_SPEC(group_size, scale_format="e8m0", scale_calculation_mode="even", is_dynamic=True):
    return FP8E5M2PerGroupSpec(
        ch_axis=-1,
        group_size=group_size,
        scale_format=scale_format,
        scale_calculation_mode=scale_calculation_mode,
        is_dynamic=is_dynamic,
    ).to_quantization_spec()


def FP4_PER_GROUP_SYM_SPEC(group_size, scale_format="e8m0", scale_calculation_mode="even", is_dynamic=True):
    return FP4PerGroupSpec(
        ch_axis=-1,
        group_size=group_size,
        scale_format=scale_format,
        scale_calculation_mode=scale_calculation_mode,
        is_dynamic=is_dynamic,
    ).to_quantization_spec()


def FP6_E2M3_PER_GROUP_SYM_SPEC(group_size, scale_format="e8m0", scale_calculation_mode="even", is_dynamic=True):
    return FP6E2M3PerGroupSpec(
        ch_axis=-1,
        group_size=group_size,
        scale_format=scale_format,
        scale_calculation_mode=scale_calculation_mode,
        is_dynamic=is_dynamic,
    ).to_quantization_spec()


def FP6_E3M2_PER_GROUP_SYM_SPEC(group_size, scale_format="e8m0", scale_calculation_mode="even", is_dynamic=True):
    return FP6E3M2PerGroupSpec(
        ch_axis=-1,
        group_size=group_size,
        scale_format=scale_format,
        scale_calculation_mode=scale_calculation_mode,
        is_dynamic=is_dynamic,
    ).to_quantization_spec()


# BFloat16 config
BFP16_PER_GROUP_SYM_SPEC = BFP16Spec(ch_axis=-1).to_quantization_spec()


# Float16 config
FLOAT16_CONFIG = QLayerConfig(input_tensors=FLOAT16_SPEC, weight=FLOAT16_SPEC)

W_FP8_A_FP8_OFP8_PER_TENSOR_CONFIG = QLayerConfig(
    input_tensors=FP8_PER_TENSOR_SPEC, weight=FP8_PER_TENSOR_SPEC, output_tensors=FP8_PER_TENSOR_SPEC
)

# Int per tensor config
W_INT4_PER_TENSOR_CONFIG = QLayerConfig(weight=INT4_PER_TENSOR_SPEC)

W_INT8_PER_TENSOR_CONFIG = QLayerConfig(weight=INT8_PER_TENSOR_SPEC)

W_MX_FP8_DYNAMIC_CONFIG = QLayerConfig(weight=OCP_MXFP8_DYNAMIC_SPEC)

W_INT8_A_INT8_PER_TENSOR_CONFIG = QLayerConfig(input_tensors=INT8_PER_TENSOR_SPEC, weight=INT8_PER_TENSOR_SPEC)

W_UINT8_A_UINT8_PER_TENSOR_CONFIG = QLayerConfig(input_tensors=UINT8_PER_TENSOR_ASPEC, weight=UINT8_PER_TENSOR_ASPEC)

W_INT8_A_INT8_PER_TENSOR_DYNAMIC_CONFIG = QLayerConfig(
    input_tensors=INT8_PER_TENSOR_DYNAMIC_SPEC, weight=INT8_PER_TENSOR_DYNAMIC_SPEC
)

# Int per Channel QConfig
W_INT8_PER_CHANNEL_CONFIG = QLayerConfig(weight=INT8_PER_CHANNEL_SPEC)

W_INT8_PER_CHANNEL_A_INT8_PER_TENSOR_CONFIG = QLayerConfig(
    input_tensors=INT8_PER_TENSOR_SPEC, weight=INT8_PER_CHANNEL_SPEC
)

W_INT8_PER_CHANNEL_A_INT8_PER_TENSOR_DYNAMIC_CONFIG = QLayerConfig(
    input_tensors=INT8_PER_TENSOR_DYNAMIC_SPEC, weight=INT8_PER_CHANNEL_SPEC
)

W_FP8_PER_CHANNEL_STATIC_A_FP8_PER_TOKEN_DYNAMIC_CONFIG = QLayerConfig(
    input_tensors=FP8_PER_TOKEN_DYNAMIC_SPEC, weight=FP8_PER_CHANNEL_SPEC
)

W_FP8_PER_TENSOR_SYM_A_FP8_PER_TENSOR_SYM_DYNAMIC_CONFIG = QLayerConfig(
    input_tensors=FP8_PER_TENSOR_SPEC_DYNAMIC, weight=FP8_PER_TENSOR_SPEC
)

W_MX_INT8_A_MX_INT8_CONFIG = QLayerConfig(
    weight=OCP_MXINT8_SPEC(is_dynamic=True), input_tensors=OCP_MXINT8_SPEC(is_dynamic=True)
)


# Int per Group QConfig
def W_UINT4_A_BFLOAT16_PER_GROUP_CONFIG(group_size: int):
    return QLayerConfig(input_tensors=BFLOAT16_SPEC, weight=UINT4_PER_GROUP_ASYM_SPEC(group_size=group_size))


def W_INT8_PER_GROUP_CONFIG(group_size: int):
    return QLayerConfig(weight=INT8_PER_GROUP_SYM_SPEC(group_size=group_size))


def W_UINT8_PER_GROUP_CONFIG(group_size: int):
    return QLayerConfig(weight=UINT8_PER_GROUP_ASYM_SPEC(group_size=group_size))


W_MXFP8_CONFIG = QLayerConfig(weight=OCP_MXFP8_STATIC_SPEC)
W_MXFP8_A_MXFP8_CONFIG = QLayerConfig(weight=OCP_MXFP8_STATIC_SPEC, input_tensors=OCP_MXFP8_DYNAMIC_SPEC)

W_INT8_A_INT8_PER_TOKEN_DYNAMIC_CONFIG = QLayerConfig(
    input_tensors=INT8_PER_TOKEN_DYNAMIC_SPEC, weight=INT8_PER_CHANNEL_SPEC
)

W_BFP16_CONFIG = QLayerConfig(weight=W_BFP16_SPEC)
W_BFP16_A_BFP16_CONFIG = QLayerConfig(input_tensors=A_BFP16_SPEC, weight=W_BFP16_SPEC)

W_MX6_CONFIG = QLayerConfig(weight=W_MX6_SPEC)
W_MX6_A_MX6_CONFIG = QLayerConfig(input_tensors=A_MX6_SPEC, weight=W_MX6_SPEC)

# quant_scheme for testing, not applied on the specific backend
W_UINT4_A_UINT4_PER_CHANNEL = QLayerConfig(
    input_tensors=UINT4_PER_CHANNEL_ASYM_SPEC, weight=UINT4_PER_CHANNEL_ASYM_SPEC
)
W_UINT4_PER_TOKEN_A_UINT4_PER_CHANNEL = QLayerConfig(
    input_tensors=UINT4_PER_TOKEN_ASYM_DYNAMIC_SPEC, weight=UINT4_PER_CHANNEL_ASYM_SPEC
)
W_UINT4_PER_TOKEN_A_INT8_PER_CHANNEL = QLayerConfig(
    input_tensors=INT8_PER_TOKEN_DYNAMIC_SPEC, weight=UINT4_PER_CHANNEL_ASYM_SPEC
)
W_UINT4_PER_CHANNEL_A_INT8_PER_TENSOR_CONFIG = QLayerConfig(
    input_tensors=INT8_PER_TENSOR_SPEC, weight=UINT4_PER_CHANNEL_SYM_SPEC
)


def W_UINT4_PER_GROUP_A_INT8_PER_TENSOR_CONFIG(group_size: int):
    return QLayerConfig(input_tensors=INT8_PER_TENSOR_SPEC, weight=UINT4_PER_GROUP_SYM_SPEC(group_size=group_size))


W_FP8_A_FP8_O_FP8_PER_CHANNEL_SYM_CONFIG = QLayerConfig(
    input_tensors=FP8_PER_TENSOR_SPEC, output_tensors=FP8_PER_TENSOR_SPEC, weight=FP8_PER_CHANNEL_SPEC
)
W_INT8_A_INT8_PER_TENSOR_PERCENTILE_CONFIG = QLayerConfig(
    input_tensors=INT8_PER_TENSOR_SPEC, weight=INT8_PER_TENSOR_PERCENTILE_SPEC
)
W_INT8_A_INT8_PER_TENSOR_MSE_CONFIG = QLayerConfig(input_tensors=INT8_PER_TENSOR_SPEC, weight=INT8_PER_TENSOR_MSE_SPEC)
W_UINT8_A_UINT8_PER_TENSOR_PERCENTILE_CONFIG = QLayerConfig(
    input_tensors=UINT8_PER_TENSOR_SPEC, weight=UINT8_PER_TENSOR_PERCENTILE_SPEC
)
W_UINT8_A_UINT8_PER_TENSOR_MSE_CONFIG = QLayerConfig(
    input_tensors=UINT8_PER_TENSOR_SPEC, weight=UINT8_PER_TENSOR_MSE_SPEC
)
W_UINT4_PER_CHANNEL_SYM_CONFIG = QLayerConfig(weight=UINT4_PER_CHANNEL_SYM_SPEC)
W_UINT4_PER_CHANNEL_ASYM_CONFIG = QLayerConfig(weight=UINT4_PER_CHANNEL_ASYM_SPEC)

W_INT4_PER_CHANNEL_ASYM_CONFIG = QLayerConfig(weight=INT4_PER_CHANNEL_ASYM_SPEC)


def W_UINT4_PER_GROUP_SYM_CONFIG(group_size: int):
    return QLayerConfig(weight=UINT4_PER_GROUP_SYM_SPEC(group_size=group_size))


def W_INT4_PER_GROUP_ASYM_CONFIG(group_size: int):
    return QLayerConfig(weight=INT4_PER_GROUP_ASYM_SPEC(group_size=group_size))


W_BFP16_PER_GROUP_SYM_CONFIG = QLayerConfig(weight=BFP16_PER_GROUP_SYM_SPEC)

W_MXFP4_DIFFS_SYM_CONFIG = QLayerConfig(weight=OCP_MX_SEPARATED_FP4_PER_GROUP_DIFFS_SPEC)
W_MXINT8_CONFIG = QLayerConfig(weight=OCP_MXINT8_SPEC(is_dynamic=False))

# Two stage config
W_FP4_SCALE_FP8_CONFIG = QLayerConfig(weight=FP4_PER_GROUP_FP8_PER_TENSOR_SCALE_SPEC)
W_FP4_A_FP4_SCALE_FP8_CONFIG = QLayerConfig(
    input_tensors=FP4_PER_GROUP_FP8_PER_TENSOR_SCALE_SPEC_DYNAMIC, weight=FP4_PER_GROUP_FP8_PER_TENSOR_SCALE_SPEC
)

INT4_PER_CHANNEL_SPEC = Int4PerChannelSpec(
    symmetric=True, scale_type="float", round_method="half_even", ch_axis=0, is_dynamic=False
).to_quantization_spec()


def INT4_PER_GROUP_SYM_SPEC(group_size: int):
    return Int4PerGroupSpec(
        symmetric=True, scale_type="float", round_method="half_even", ch_axis=1, is_dynamic=False, group_size=group_size
    ).to_quantization_spec()


def INT3_PER_CHANNEL_ASYM_SPEC(group_size: int):
    return Int3PerChannelSpec(
        symmetric=False,
        scale_type="float",
        round_method="half_even",
        ch_axis=0,
        is_dynamic=False,
        group_size=group_size,
    ).to_quantization_spec()


def INT3_PER_GROUP_ASYM_SPEC(group_size: int):
    return Int3PerGroupSpec(
        symmetric=False,
        scale_type="float",
        round_method="half_even",
        ch_axis=1,
        is_dynamic=False,
        group_size=group_size,
    ).to_quantization_spec()


def INT2_PER_GROUP_ASYM_SPEC(group_size: int):
    return Int2PerGroupSpec(
        symmetric=False,
        scale_type="float",
        round_method="half_even",
        ch_axis=1,
        is_dynamic=False,
        group_size=group_size,
    ).to_quantization_spec()


W_FP8_A_FP8_PER_TENSOR_CONFIG = QLayerConfig(input_tensors=FP8_PER_TENSOR_SPEC, weight=FP8_PER_TENSOR_SPEC)
W_INT4_PER_CHANNEL_CONFIG = QLayerConfig(weight=INT4_PER_CHANNEL_SPEC)
W_INT3_PER_CHANNEL_CONFIG = QLayerConfig(weight=INT3_PER_CHANNEL_ASYM_SPEC)


def W_INT4_PER_GROUP_SYM_CONFIG(group_size: int):
    return QLayerConfig(weight=INT4_PER_GROUP_SYM_SPEC(group_size=group_size))


def W_UINT4_PER_GROUP_CONFIG(group_size: int):
    return QLayerConfig(weight=UINT4_PER_GROUP_ASYM_SPEC(group_size=group_size))


def W_INT3_PER_GROUP_CONFIG(group_size: int):
    return QLayerConfig(weight=INT3_PER_GROUP_ASYM_SPEC(group_size=group_size))


def W_INT2_PER_GROUP_CONFIG(group_size: int):
    return QLayerConfig(weight=INT2_PER_GROUP_ASYM_SPEC(group_size=group_size))


QUANT_SCHEME_TO_CONFIG = {
    "no_quant": QLayerConfig(),
    "w_bfp16": W_BFP16_CONFIG,
    "w_bfp16_a_bfp16": W_BFP16_A_BFP16_CONFIG,
    "w_bfp16_per_group_sym": W_BFP16_PER_GROUP_SYM_CONFIG,
    "w_fp4_a_fp4_scale_fp8": W_FP4_A_FP4_SCALE_FP8_CONFIG,
    "w_fp4_scale_fp8": W_FP4_SCALE_FP8_CONFIG,
    "w_fp8_a_fp8": W_FP8_A_FP8_PER_TENSOR_CONFIG,
    "w_fp8_a_fp8_o_fp8": W_FP8_A_FP8_OFP8_PER_TENSOR_CONFIG,
    "w_fp8_per_channel_sym": W_FP8_A_FP8_O_FP8_PER_CHANNEL_SYM_CONFIG,
    "w_int4_per_channel_asym": W_INT4_PER_CHANNEL_ASYM_CONFIG,
    "w_int4_per_channel_sym": W_INT4_PER_CHANNEL_CONFIG,
    "w_int8_a_int8_per_tensor_sym": W_INT8_A_INT8_PER_TENSOR_CONFIG,
    "w_int8_a_int8_per_tensor_sym_dynamic": W_INT8_A_INT8_PER_TENSOR_DYNAMIC_CONFIG,
    # only support batch_size=1 for activation per-token
    "w_int8_a_int8_per_token_dynamic": W_INT8_A_INT8_PER_TOKEN_DYNAMIC_CONFIG,
    "w_fp8_per_channel_static_a_fp8_per_token_dynamic": W_FP8_PER_CHANNEL_STATIC_A_FP8_PER_TOKEN_DYNAMIC_CONFIG,
    "w_int8_per_channel_a_int8_per_tensor_sym": W_INT8_PER_CHANNEL_A_INT8_PER_TENSOR_CONFIG,
    "w_int8_per_channel_a_int8_per_tensor_sym_dynamic": W_INT8_PER_CHANNEL_A_INT8_PER_TENSOR_DYNAMIC_CONFIG,
    "w_int8_per_group_sym": W_INT8_PER_GROUP_CONFIG,
    "w_int8_per_tensor_mse": W_INT8_A_INT8_PER_TENSOR_MSE_CONFIG,
    "w_int8_per_tensor_percentile": W_INT8_A_INT8_PER_TENSOR_PERCENTILE_CONFIG,
    "w_int8_per_tensor_sym": W_INT8_PER_TENSOR_CONFIG,
    "w_mx6": W_MX6_CONFIG,
    "w_mx6_a_mx6": W_MX6_A_MX6_CONFIG,
    "w_mxfp4_diffs": W_MXFP4_DIFFS_SYM_CONFIG,
    "w_mxfp8": W_MXFP8_CONFIG,
    "w_mxfp8_a_mxfp8": W_MXFP8_A_MXFP8_CONFIG,
    "w_mxint8": W_MXINT8_CONFIG,
    "w_uint4_a_uint4_per_channel": W_UINT4_A_UINT4_PER_CHANNEL,
    "w_uint4_per_token_a_uint4_per_channel": W_UINT4_PER_TOKEN_A_UINT4_PER_CHANNEL,
    "w_uint4_per_channel_a_int8_per_tensor": W_UINT4_PER_CHANNEL_A_INT8_PER_TENSOR_CONFIG,
    "w_uint4_per_channel_asym": W_UINT4_PER_CHANNEL_ASYM_CONFIG,
    "w_uint4_per_channel_sym": W_UINT4_PER_CHANNEL_SYM_CONFIG,
    "w_uint4_per_group_a_int8_per_tensor": W_UINT4_PER_GROUP_A_INT8_PER_TENSOR_CONFIG,
    "w_uint4_per_token_a_int8_per_channel": W_UINT4_PER_TOKEN_A_INT8_PER_CHANNEL,
    "w_uint8_a_uint8_per_tensor_asym": W_UINT8_A_UINT8_PER_TENSOR_CONFIG,
    "w_uint8_per_group_asym": W_UINT8_PER_GROUP_CONFIG,
    "w_uint8_per_tensor_mse": W_UINT8_A_UINT8_PER_TENSOR_MSE_CONFIG,
    "w_uint8_per_tensor_percentile": W_UINT8_A_UINT8_PER_TENSOR_PERCENTILE_CONFIG,
    "w_int3_per_channel_asym": W_INT3_PER_CHANNEL_CONFIG,
    "w_uint4_a_bfloat16_per_group_asym": W_UINT4_A_BFLOAT16_PER_GROUP_CONFIG,
    "w_int4_per_group_asym": W_INT4_PER_GROUP_ASYM_CONFIG,
    "w_uint4_per_group_sym": W_UINT4_PER_GROUP_SYM_CONFIG,
    "w_int4_per_group_sym": W_INT4_PER_GROUP_SYM_CONFIG,
    "w_uint4_per_group_asym": W_UINT4_PER_GROUP_CONFIG,
    "w_int3_per_group_asym": W_INT3_PER_GROUP_CONFIG,
    "w_int2_per_group_asym": W_INT2_PER_GROUP_CONFIG,
    "w_fp8_per_tensor_sym_a_fp8_per_tensor_sym_dynamic": W_FP8_PER_TENSOR_SYM_A_FP8_PER_TENSOR_SYM_DYNAMIC_CONFIG,
    "mx_fp8_dynamic": W_MX_FP8_DYNAMIC_CONFIG,
    "w_mxint8_a_mxint8": W_MX_INT8_A_MX_INT8_CONFIG,
}


def get_quantization_config(quant_scheme: str, group_size: int | None):
    quantization_config = QUANT_SCHEME_TO_CONFIG[quant_scheme]

    if callable(quantization_config):
        quantization_config = quantization_config(group_size=group_size)

    return quantization_config


def get_global_config(
    quant_scheme: str, group_size: int, scale_format: str = "e4m3", scale_calculation_mode: str = "even"
) -> QLayerConfig:
    if quant_scheme not in SUPPORTED_QUANT_SCHEME:
        raise ValueError(
            f"The quant_scheme {quant_scheme} is not supported, only {SUPPORTED_QUANT_SCHEME} are supported."
        )

    if quant_scheme in QUANT_SCHEME_TO_CONFIG:
        global_quant_config = get_quantization_config(quant_scheme, group_size)
    elif quant_scheme == "w_mxfp6_e3m2":
        global_quant_config = QLayerConfig(weight=OCP_MXFP6_E3M2_SPEC(scale_calculation_mode, False))
    elif quant_scheme == "w_mxfp6_e2m3":
        global_quant_config = QLayerConfig(weight=OCP_MXFP6_E2M3_SPEC(scale_calculation_mode, False))
    elif quant_scheme == "w_mxfp4_a_fp8_per_tensor":
        global_quant_config = QLayerConfig(
            input_tensors=FP8_PER_TENSOR_SPEC, weight=OCP_MXFP4_SPEC(scale_calculation_mode, False)
        )
    elif quant_scheme == "w_mxfp4_a_mxfp4":
        global_quant_config = QLayerConfig(
            input_tensors=FP4_PER_GROUP_SYM_SPEC(group_size, "e8m0", scale_calculation_mode, True),
            weight=FP4_PER_GROUP_SYM_SPEC(group_size, "e8m0", scale_calculation_mode, False),
        )
    elif quant_scheme == "w_fp4_a_fp4_dynamic_per_group_sym_gs16_scale_e8m0":
        global_quant_config = QLayerConfig(
            input_tensors=FP4_PER_GROUP_SYM_DYNAMIC_GS16_SPEC, weight=FP4_PER_GROUP_SYM_STATIC_GS16_SPEC
        )
    elif quant_scheme == "w_mxfp4_a_mxfp6_e2m3":
        global_quant_config = QLayerConfig(
            input_tensors=OCP_MXFP6_E2M3_SPEC(scale_calculation_mode, True),
            weight=OCP_MXFP4_SPEC(scale_calculation_mode, False),
        )
    elif quant_scheme == "w_mxfp4_a_mxfp6_e3m2":
        global_quant_config = QLayerConfig(
            input_tensors=OCP_MXFP6_E3M2_SPEC(scale_calculation_mode, True),
            weight=OCP_MXFP4_SPEC(scale_calculation_mode, False),
        )
    elif quant_scheme == "w_mxfp4_a_mxfp8":
        global_quant_config = QLayerConfig(
            input_tensors=OCP_MXFP8_E4M3_SPEC(scale_calculation_mode, True),
            weight=OCP_MXFP4_SPEC(scale_calculation_mode, False),
        )
    elif quant_scheme == "w_mxfp4":
        global_quant_config = QLayerConfig(weight=OCP_MXFP4_SPEC(scale_calculation_mode, False))
    elif quant_scheme == "w_fp4_per_group":
        global_quant_config = QLayerConfig(weight=FP4_PER_GROUP_SYM_SPEC(group_size, scale_format, None, False))
    elif quant_scheme == "w_mxfp6_e2m3_a_mxfp6_e2m3":
        global_quant_config = QLayerConfig(
            input_tensors=OCP_MXFP6_E2M3_SPEC(scale_calculation_mode, True),
            weight=OCP_MXFP6_E2M3_SPEC(scale_calculation_mode, False),
        )
    elif quant_scheme == "w_mxfp6_e3m2_a_mxfp6_e3m2":
        global_quant_config = QLayerConfig(
            input_tensors=OCP_MXFP6_E3M2_SPEC(scale_calculation_mode, True),
            weight=OCP_MXFP6_E3M2_SPEC(scale_calculation_mode, False),
        )
    elif quant_scheme == "w_fp6_e2m3_per_group_a_fp6_e2m3_per_group":
        global_quant_config = QLayerConfig(
            input_tensors=FP6_E2M3_PER_GROUP_SYM_SPEC(group_size, scale_format, None, True),
            weight=FP6_E2M3_PER_GROUP_SYM_SPEC(group_size, scale_format, None, False),
        )
    elif quant_scheme == "w_fp6_e3m2_per_group_a_fp6_e3m2_per_group":
        global_quant_config = QLayerConfig(
            input_tensors=FP6_E3M2_PER_GROUP_SYM_SPEC(group_size, scale_format, None, True),
            weight=FP6_E3M2_PER_GROUP_SYM_SPEC(group_size, scale_format, None, False),
        )
    else:
        raise ValueError(f"please set global quant config for {quant_scheme} at customized_configuration.py")

    return global_quant_config


"""
Instructions for Setting Up Quark Quantization Configuration:
Step 1: Configure `QTensorConfig` for torch.Tensors. Specify attributes such as dtype, observer_method, etc.
Step 2: Establish `QLayerConfig` for nn.Module. Define the QTensorConfig of input_tensors, output_tensors, weight, and bias.
Step 3: Set up the overall `QConfig` for the model. This includes:
        - global_quant_config (required)
        - layer_type_quant_config
        - layer_quant_config
        - kv_cache_quant_config
        - exclude
        - pre_quant_opt_config
        - algo_config
        - quant_mode
"""

# Step 1: Configure `DataTypeSpec` for torch.Tensors. Specify attributes such as dtype, observer_method, etc. More customer settings refer customized_configuration.py
FP8_PER_TENSOR_SPEC = FP8E4M3PerTensorSpec(observer_method="min_max", is_dynamic=False).to_quantization_spec()
FP8_PER_TENSOR_SPEC_DYNAMIC = FP8E4M3PerTensorSpec(observer_method="min_max", is_dynamic=True).to_quantization_spec()
INT4_PER_CHANNEL_SPEC = Int4PerChannelSpec(
    symmetric=True, scale_type="float", round_method="half_even", ch_axis=0, is_dynamic=False
).to_quantization_spec()
MXFP8_PER_GROUP_SPEC = OCP_MXFP8_E4M3_SPEC(is_dynamic=True)


# Step 3: Set up the overall `QConfig` for the model.
def get_config(args: argparse.Namespace, model_type: str) -> QConfig:
    quant_scheme = args.quant_scheme
    model_dir = args.model_dir
    kv_cache_dtype = args.kv_cache_dtype
    attention_dtype = args.attention_dtype
    moe_experts_second_step_config = args.moe_experts_second_step_config
    exclude_layers = args.exclude_layers
    quant_algo = args.quant_algo
    quant_algo_config_file = args.quant_algo_config_file
    group_size_per_layer = args.group_size_per_layer
    scale_format = args.scale_format
    scale_calculation_mode = args.scale_calculation_mode
    min_kv_scale = args.min_kv_scale

    if quant_scheme in DEPRECATED_QUANT_SCHEME:
        print(
            f"[WARNING] The quantization scheme `'{quant_scheme}'` is deprecated and will be removed in the next AMD Quark release in favor of `'{DEPRECATED_QUANT_SCHEME[quant_scheme]}'`. Please use `--quant_scheme {DEPRECATED_QUANT_SCHEME[quant_scheme]}`."
        )

        quant_scheme = DEPRECATED_QUANT_SCHEME[quant_scheme]

    if quant_scheme in OCP_MX_QUANT_SCHEME and args.group_size != 32:
        logger.warning(
            f"OCP MX quantization requires a group_size of 32. The specified group_size {args.group_size} has been automatically replaced with 32."
        )
        args.group_size = 32
    group_size = args.group_size

    if quant_algo and quant_algo_config_file:
        if len(quant_algo) != len(quant_algo_config_file):
            raise ValueError(
                "Mismatch: The number of '--quant_algo' must match the number of '--quant_algo_config_file'."
            )

    supported_kv_cache_type = {
        "fp8": FP8_PER_TENSOR_SPEC,
        "fp8_dynamic": FP8_PER_TENSOR_SPEC_DYNAMIC,
        "int8_per_tensor_static": INT8_PER_TENSOR_SPEC,
        "int8_per_tensor_dynamic": INT8_PER_TENSOR_DYNAMIC_SPEC,
        "int8_per_token": INT8_PER_TOKEN_DYNAMIC_SPEC,
        "uint4": UINT4_PER_CHANNEL_ASYM_DYNAMIC_SPEC,
        "mxfp8": MXFP8_PER_GROUP_SPEC,
        "fp4_per_group": FP4_PER_GROUP_SYM_SPEC(group_size, scale_format, None, True),
        "mxfp4": OCP_MXFP4_SPEC(scale_calculation_mode, True),
        "fp6e2m3_per_group": FP6_E2M3_PER_GROUP_SYM_SPEC(group_size, scale_format, None, True),
        "mxfp6_e2m3": OCP_MXFP6_E2M3_SPEC(scale_calculation_mode, True),
        "fp6e3m2_per_group": FP6_E3M2_PER_GROUP_SYM_SPEC(group_size, scale_format, None, True),
        "mxfp6_e3m2": OCP_MXFP6_E3M2_SPEC(scale_calculation_mode, True),
    }

    if kv_cache_dtype is not None and kv_cache_dtype not in supported_kv_cache_type:
        raise ValueError(f"The kv_cache_dtype='{kv_cache_dtype}' is not supported, only {supported_kv_cache_type} are.")

    global_quant_config = get_global_config(quant_scheme, group_size, scale_format, scale_calculation_mode)

    # Set up `layer_quant_config` and `kv_cache_quant_config`
    layer_quant_config = {}
    kv_cache_quant_config = {}
    kv_cache_group = []
    if kv_cache_dtype is not None:
        kv_cache_spec = supported_kv_cache_type[kv_cache_dtype]

        if model_type not in MODEL_NAME_KV_LAYERS_MAP:
            raise ValueError(
                f"KV cache configuration of {model_type} could not be supported automaticly,"
                "please add the KV layers in MODEL_NAME_KV_LAYERS_MAP"
            )

        kv_layers_name = MODEL_NAME_KV_LAYERS_MAP[model_type]
        kv_cache_group = kv_layers_name
        for layer_name in kv_layers_name:
            kv_cache_quant_config[layer_name] = QLayerConfig(
                input_tensors=global_quant_config.input_tensors,
                weight=global_quant_config.weight,
                output_tensors=kv_cache_spec,
            )
        layer_quant_config = kv_cache_quant_config.copy()

    group_size_per_layer = group_size_per_layer or []
    for layer, group_size in group_size_per_layer:
        try:
            group_size = int(group_size)
        except ValueError:
            raise ValueError(f"Invalid group size '{group_size}' for layer '{layer}'. Group size must be an integer.")
        layer_config = layer_quant_config.get(layer, copy.deepcopy(global_quant_config))
        layer_config.weight.group_size = group_size
        layer_quant_config[layer] = layer_config

    if attention_dtype is not None:
        if attention_dtype == "fp8":
            attn_qspec = FP8_PER_TENSOR_SPEC
        else:
            raise ValueError(f"Attention dtype {attention_dtype} is not supported currently.")

        if model_type not in MODEL_NAME_Q_LAYERS_MAP:
            raise ValueError(
                f"Q_proj configuration of {model_type} could not be supported automaticly,"
                "please add the q_proj layers in MODEL_NAME_Q_LAYERS_MAP"
            )

        q_layers_name = MODEL_NAME_Q_LAYERS_MAP[model_type]
        layer_quant_config[q_layers_name] = QLayerConfig(
            input_tensors=global_quant_config.input_tensors,
            weight=global_quant_config.weight,
            output_tensors=attn_qspec,
        )
    else:
        attn_qspec = None

    #  Add MoE experts second step quantization configuration
    if moe_experts_second_step_config is not None:
        assert moe_experts_second_step_config in ["w_int4_per_channel_sym"], (
            "Currently, only w_int4_per_channel_sym is supported for MoE experts second step quantization, "
            "please add the MoE experts second step quantization configuration in quantize_quark.py"
        )

        assert model_type in MOE_MODEL_NAME_EXPERTS_LAYERS_MAP, (
            f"Currently, {model_type} is not supported for MoE experts second step quantization, "
            f"please add {model_type} model in MOE_MODEL_NAME_EXPERTS_LAYERS_MAP"
        )

        if moe_experts_second_step_config == "w_int4_per_channel_sym":
            weight_quant_spec = ProgressiveSpec(
                first_stage=global_quant_config.weight, second_stage=INT4_PER_CHANNEL_SPEC
            )

        experts_layers_name = MOE_MODEL_NAME_EXPERTS_LAYERS_MAP[model_type]
        for layer_name in experts_layers_name:
            layer_quant_config[layer_name] = QLayerConfig(
                input_tensors=global_quant_config.input_tensors,
                weight=weight_quant_spec.to_quantization_spec(),
                output_tensors=global_quant_config.output_tensors,
            )

    # Set up `exclude`
    if "c4ai-command-r-08-2024" in model_dir.lower():  # no quantization for particular layer
        MODEL_NAME_EXCLUDE_LAYERS_MAP["cohere"].append("*2.down_proj")

    if exclude_layers is None:
        if model_type in MODEL_NAME_EXCLUDE_LAYERS_MAP:
            EXCLUDE_LAYERS = MODEL_NAME_EXCLUDE_LAYERS_MAP[model_type]
        else:
            EXCLUDE_LAYERS = ["lm_head"]
            import warnings

            warnings.warn(
                f"Exclude layers configuration for {model_type} could not be supported automatically."
                'Using EXCLUDE_LAYERS = ["lm_head"]. Please customize the exclude layers in MODEL_NAME_EXCLUDE_LAYERS_MAP.',
                UserWarning,
            )
    else:
        EXCLUDE_LAYERS = exclude_layers

    # Set up `algo_config`
    algo_configs = []
    if quant_algo is not None:
        for i in range(len(quant_algo)):
            algo = quant_algo[i]
            algo_config_file = (
                quant_algo_config_file[i]
                if quant_algo_config_file is not None and quant_algo_config_file[i] != ""
                else None
            )
            algo_config = load_algo_config(algo, quant_scheme, algo_config_file, model_type)
            algo_configs.append(algo_config)

    quant_config = QConfig(
        global_quant_config=global_quant_config,
        layer_quant_config=layer_quant_config,
        kv_cache_quant_config=kv_cache_quant_config,
        kv_cache_group=kv_cache_group,
        min_kv_scale=min_kv_scale,
        softmax_quant_spec=attn_qspec,
        exclude=EXCLUDE_LAYERS,
        algo_config=algo_configs,
    )

    return quant_config


def load_algo_config(quant_algo, quant_scheme, quant_algo_config_file_path, model_type):
    if quant_algo == "rotation":
        default_algo_config_file = Path("models", model_type, "rotation_config.json")
    elif quant_algo == "quarot":
        default_algo_config_file = Path("models", model_type, "quarot_config.json")
    elif quant_algo == "smoothquant":
        default_algo_config_file = Path("models", model_type, "smooth_config.json")
    elif quant_algo == "awq":
        default_algo_config_file = Path("models", model_type, "awq_config.json")
    elif quant_algo == "autosmoothquant":
        default_algo_config_file = Path("models", model_type, "autosmoothquant_config.json")
    elif quant_algo == "gptq":
        if quant_scheme not in ["w_uint4_per_group_asym", "w_uint4_per_channel_asym", "w_mxfp4_a_mxfp4"]:
            logger.warning(
                f"GPTQ is only tested with uint4_per_group, w_uint4_per_channel_asym, and w_mxfp4_a_mxfp4 quantization in Quark, be careful to apply GPTQ on {quant_scheme}."
            )
        default_algo_config_file = Path("models", model_type, "gptq_config.json")
    elif quant_algo == "qronos":
        default_algo_config_file = Path("model", model_type, "qronos_config.json")

    quant_algo_config_file_path = (
        quant_algo_config_file_path if quant_algo_config_file_path else default_algo_config_file
    )
    quant_algo_config_file_path = os.path.join(os.path.dirname(__file__), quant_algo_config_file_path)
    if os.path.exists(quant_algo_config_file_path):
        algo_config = load_quant_algo_config_from_file(quant_algo_config_file_path)
    elif quant_algo_config_file_path:
        raise ValueError(
            f"The quantization configuration: {quant_algo_config_file_path}, does not exist."
            "Please ensure this is the correct path."
        )
    else:
        if quant_algo == "awq":
            algo_config = AWQConfig()
        elif quant_algo == "autosmoothquant":
            algo_config = AutoSmoothQuantConfig()
        else:
            raise ValueError("Missing quantization algorithm configuration")
    return algo_config
