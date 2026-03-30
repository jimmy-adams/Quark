from types import SimpleNamespace

from quark.torch import LLMTemplate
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


def INT2_PER_GROUP_ASYM_SPEC(group_size: int):
    return Int2PerGroupSpec(
        symmetric=False,
        scale_type="float",
        round_method="half_even",
        ch_axis=1,
        is_dynamic=False,
        group_size=group_size,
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


def INT4_PER_GROUP_ASYM_SPEC(group_size: int):
    return Int4PerGroupSpec(
        scale_type="float", ch_axis=1, is_dynamic=False, group_size=group_size
    ).to_quantization_spec()


def INT4_PER_GROUP_SYM_SPEC(group_size: int):
    return Int4PerGroupSpec(
        symmetric=True, scale_type="float", round_method="half_even", ch_axis=1, is_dynamic=False, group_size=group_size
    ).to_quantization_spec()


def INT8_PER_GROUP_SYM_SPEC(group_size: int):
    return Int8PerGroupSpec(
        symmetric=True, scale_type="float", round_method="half_even", ch_axis=1, is_dynamic=False, group_size=group_size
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


def UINT4_PER_GROUP_ASYM_SPEC(group_size: int):
    return Uint4PerGroupSpec(
        scale_type="float", ch_axis=1, is_dynamic=False, group_size=group_size
    ).to_quantization_spec()


def UINT4_PER_GROUP_SYM_SPEC(group_size: int):
    return Uint4PerGroupSpec(
        scale_type="float", ch_axis=1, is_dynamic=False, group_size=group_size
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


A_BFP16_SPEC = BFP16Spec(ch_axis=-1).to_quantization_spec()

A_MX6_SPEC = MX6Spec(ch_axis=-1, block_size=32).to_quantization_spec()

BFLOAT16_SPEC = Bfloat16Spec().to_quantization_spec()

BFP16_PER_GROUP_SYM_SPEC = BFP16Spec(ch_axis=-1).to_quantization_spec()

FLOAT16_SPEC = Float16Spec().to_quantization_spec()

FP4_PER_GROUP_FP8_PER_TENSOR_SCALE_SPEC = ScaleQuantSpec(
    first_stage=FP4PerGroupSpec(ch_axis=-1, group_size=16, is_dynamic=False),
    second_stage=FP8E4M3PerTensorSpec(observer_method="min_max", is_dynamic=False),
).to_quantization_spec()

FP4_PER_GROUP_FP8_PER_TENSOR_SCALE_SPEC_MIXED_DYNAMIC = ScaleQuantSpec(
    first_stage=FP4PerGroupSpec(ch_axis=-1, group_size=16, is_dynamic=True),
    second_stage=FP8E4M3PerTensorSpec(observer_method="min_max", is_dynamic=False),
).to_quantization_spec()

FP4_PER_GROUP_SYM_DYNAMIC_GS16_SPEC = FP4PerGroupSpec(
    ch_axis=-1, group_size=16, is_dynamic=True, scale_format="e8m0", scale_calculation_mode="even"
).to_quantization_spec()

FP4_PER_GROUP_SYM_STATIC_GS16_SPEC = FP4PerGroupSpec(
    ch_axis=-1, group_size=16, is_dynamic=False, scale_format="e8m0", scale_calculation_mode="even"
).to_quantization_spec()

FP8_PER_TENSOR_SPEC = FP8E4M3PerTensorSpec(observer_method="min_max", is_dynamic=False).to_quantization_spec()

FP8_PER_TENSOR_SPEC_DYNAMIC = FP8E4M3PerTensorSpec(observer_method="min_max", is_dynamic=True).to_quantization_spec()

FP8_PER_CHANNEL_SPEC = FP8E4M3PerChannelSpec(is_dynamic=False, ch_axis=0).to_quantization_spec()

FP8_PER_TOKEN_DYNAMIC_SPEC = FP8E4M3PerChannelSpec(is_dynamic=True, ch_axis=1).to_quantization_spec()

INT4_PER_CHANNEL_SPEC = Int4PerChannelSpec(
    symmetric=True, scale_type="float", round_method="half_even", ch_axis=0, is_dynamic=False
).to_quantization_spec()

INT4_PER_TENSOR_SPEC = Int4PerTensorSpec(
    observer_method="min_max", symmetric=True, scale_type="float", round_method="half_even", is_dynamic=False
).to_quantization_spec()

INT4_PER_CHANNEL_ASYM_SPEC = Int4PerChannelSpec(
    symmetric=False, scale_type="float", round_method="half_even", ch_axis=0, is_dynamic=False
).to_quantization_spec()

INT8_PER_CHANNEL_SPEC = Int8PerChannelSpec(
    symmetric=True, scale_type="float", round_method="half_even", ch_axis=0, is_dynamic=False
).to_quantization_spec()

INT8_PER_TENSOR_SPEC = Int8PerTensorSpec(
    observer_method="min_max", symmetric=True, scale_type="float", round_method="half_even", is_dynamic=False
).to_quantization_spec()

INT8_PER_TOKEN_DYNAMIC_SPEC = Int8PerChannelSpec(
    symmetric=True, scale_type="float", round_method="half_even", ch_axis=1, is_dynamic=True
).to_quantization_spec()

INT8_PER_TENSOR_DYNAMIC_SPEC = Int8PerTensorSpec(
    observer_method="min_max", symmetric=True, scale_type="float", round_method="half_even", is_dynamic=True
).to_quantization_spec()

INT8_PER_TENSOR_MSE_SPEC = Int8PerTensorSpec(
    observer_method="MSE", symmetric=True, scale_type="float", round_method="half_even", is_dynamic=False
).to_quantization_spec()

INT8_PER_TENSOR_PERCENTILE_SPEC = Int8PerTensorSpec(
    observer_method="percentile", symmetric=True, scale_type="float", round_method="half_even", is_dynamic=False
).to_quantization_spec()

MXFP8_PER_GROUP_SPEC = OCP_MXFP8_E4M3_SPEC(is_dynamic=True)

OCP_MXFP8_STATIC_SPEC = OCP_MXFP8E4M3Spec(ch_axis=-1, is_dynamic=False).to_quantization_spec()

OCP_MXFP8_DYNAMIC_SPEC = OCP_MXFP8E4M3Spec(ch_axis=-1, is_dynamic=True).to_quantization_spec()

OCP_MX_SEPARATED_FP4_PER_GROUP_DIFFS_SPEC = OCP_MXFP4DiffsSpec(ch_axis=-1, is_dynamic=False).to_quantization_spec()

UINT4_PER_CHANNEL_ASYM_DYNAMIC_SPEC = Uint4PerChannelSpec(
    symmetric=False, scale_type="float", round_method="half_even", ch_axis=0, is_dynamic=True
).to_quantization_spec()

UINT4_PER_CHANNEL_ASYM_SPEC = Uint4PerChannelSpec(
    symmetric=False, scale_type="float", round_method="half_even", ch_axis=0, is_dynamic=False
).to_quantization_spec()

UINT4_PER_CHANNEL_SYM_SPEC = Uint4PerChannelSpec(
    symmetric=True, scale_type="float", round_method="half_even", ch_axis=0, is_dynamic=False
).to_quantization_spec()

UINT4_PER_TOKEN_ASYM_DYNAMIC_SPEC = Uint4PerChannelSpec(
    symmetric=False, scale_type="float", round_method="half_even", ch_axis=1, is_dynamic=True
).to_quantization_spec()

UINT8_PER_TENSOR_ASPEC = Uint8PerTensorSpec(
    observer_method="min_max", symmetric=False, scale_type="float", round_method="half_even", is_dynamic=False
).to_quantization_spec()

UINT8_PER_TENSOR_MSE_SPEC = Uint8PerTensorSpec(
    observer_method="MSE", symmetric=True, scale_type="float", round_method="half_even", is_dynamic=False
).to_quantization_spec()

UINT8_PER_TENSOR_PERCENTILE_SPEC = Uint8PerTensorSpec(
    observer_method="percentile", symmetric=True, scale_type="float", round_method="half_even", is_dynamic=False
).to_quantization_spec()

UINT8_PER_TENSOR_SPEC = Uint8PerTensorSpec(
    observer_method="min_max", symmetric=True, scale_type="float", round_method="half_even", is_dynamic=False
).to_quantization_spec()

W_BFP16_SPEC = BFP16Spec(ch_axis=-1).to_quantization_spec()

W_MX6_SPEC = MX6Spec(ch_axis=-1, block_size=32).to_quantization_spec()


def register_w_mx6(params: dict):
    w_mx6 = QLayerConfig(weight=W_MX6_SPEC)
    LLMTemplate.register_scheme("w_mx6", config=w_mx6)
    print("[INFO]: Registered quantization scheme 'w_mx6'")


def register_w_mxfp4(params: dict):
    scale_calculation_mode = params.get("scale_calculation_mode", "even")
    w_mxfp4 = QLayerConfig(weight=OCP_MXFP4_SPEC(scale_calculation_mode, False))
    LLMTemplate.register_scheme("w_mxfp4", config=w_mxfp4)
    print("[INFO]: Registered quantization scheme 'w_mxfp4'")


def register_w_mxfp4_a_mxfp6_e3m2(params: dict):
    scale_calculation_mode = params.get("scale_calculation_mode", "even")
    w_mxfp4_a_mxfp6_e3m2 = QLayerConfig(
        input_tensors=OCP_MXFP6_E3M2_SPEC(scale_calculation_mode, True),
        weight=OCP_MXFP4_SPEC(scale_calculation_mode, False),
    )
    LLMTemplate.register_scheme("w_mxfp4_a_mxfp6_e3m2", config=w_mxfp4_a_mxfp6_e3m2)
    print("[INFO]: Registered quantization scheme 'w_mxfp4_a_mxfp6_e3m2'")


def register_w_mxfp4_a_mxfp6_e2m3(params: dict):
    scale_calculation_mode = params.get("scale_calculation_mode", "even")
    w_mxfp4_a_mxfp6_e2m3 = QLayerConfig(
        input_tensors=OCP_MXFP6_E3M2_SPEC(scale_calculation_mode, True),
        weight=OCP_MXFP4_SPEC(scale_calculation_mode, False),
    )
    LLMTemplate.register_scheme("w_mxfp4_a_mxfp6_e2m3", config=w_mxfp4_a_mxfp6_e2m3)
    print("[INFO]: Registered quantization scheme 'w_mxfp4_a_mxfp6_e2m3'")


def register_w_mxfp4_a_mxfp8(params: dict):
    scale_calculation_mode = params.get("scale_calculation_mode", "even")
    w_mxfp4_a_mxfp8 = QLayerConfig(
        input_tensors=OCP_MXFP8_E4M3_SPEC(scale_calculation_mode, True),
        weight=OCP_MXFP4_SPEC(scale_calculation_mode, False),
    )
    LLMTemplate.register_scheme("w_mxfp4_a_mxfp8", config=w_mxfp4_a_mxfp8)
    print("[INFO]: Registered quantization scheme 'w_mxfp4_a_mxfp8'")


def register_w_mxfp4_a_fp8_per_tensor(params: dict):
    scale_calculation_mode = params.get("scale_calculation_mode", "even")
    w_mxfp4_a_fp8_per_tensor = QLayerConfig(
        input_tensors=FP8_PER_TENSOR_SPEC, weight=OCP_MXFP4_SPEC(scale_calculation_mode, False)
    )
    LLMTemplate.register_scheme("w_mxfp4_a_fp8_per_tensor", config=w_mxfp4_a_fp8_per_tensor)
    print("[INFO]: Registered quantization scheme 'w_mxfp4_a_fp8_per_tensor'")


def register_w_mxfp4_diffs(params: dict):
    w_mxfp4_diffs = QLayerConfig(weight=OCP_MX_SEPARATED_FP4_PER_GROUP_DIFFS_SPEC)
    LLMTemplate.register_scheme("w_mxfp4_diffs", config=w_mxfp4_diffs)
    print("[INFO]: Registered quantization scheme 'w_mxfp4_diffs'")


def register_w_mxfp6_e2m3(params: dict):
    scale_calculation_mode = params.get("scale_calculation_mode", "even")
    w_mxfp6_e2m3 = QLayerConfig(weight=OCP_MXFP6_E2M3_SPEC(scale_calculation_mode, False))
    LLMTemplate.register_scheme("w_mxfp6_e2m3", config=w_mxfp6_e2m3)
    print("[INFO]: Registered quantization scheme 'w_mxfp6_e2m3'")


def register_w_mxfp6_e3m2(params: dict):
    scale_calculation_mode = params.get("scale_calculation_mode", "even")
    w_mxfp6_e3m2 = QLayerConfig(weight=OCP_MXFP6_E3M2_SPEC(scale_calculation_mode, False))
    LLMTemplate.register_scheme("w_mxfp6_e3m2", config=w_mxfp6_e3m2)
    print("[INFO]: Registered quantization scheme 'w_mxfp6_e3m2'")


def register_w_mxfp8(params: dict):
    w_mxfp8 = QLayerConfig(weight=OCP_MXFP8_STATIC_SPEC)
    LLMTemplate.register_scheme("w_mxfp8", config=w_mxfp8)
    print("[INFO]: Registered quantization scheme 'w_mxfp8'")


def register_w_mxfp8_a_mxfp8(params: dict):
    w_mxfp8_a_mxfp8 = QLayerConfig(weight=OCP_MXFP8_STATIC_SPEC, input_tensors=OCP_MXFP8_DYNAMIC_SPEC)
    LLMTemplate.register_scheme("w_mxfp8_a_mxfp8", config=w_mxfp8_a_mxfp8)
    print("[INFO]: Registered quantization scheme 'w_mxfp8_a_mxfp8'")


def register_w_mxint8(params: dict):
    w_mxint8 = QLayerConfig(weight=OCP_MXINT8_SPEC(is_dynamic=False))
    LLMTemplate.register_scheme("w_mxint8", config=w_mxint8)
    print("[INFO]: Registered quantization scheme 'w_mxint8'")


def register_w_mxint8_a_mxint8(params: dict):
    w_mxint8_a_mxint8 = QLayerConfig(
        weight=OCP_MXINT8_SPEC(is_dynamic=True), input_tensors=OCP_MXINT8_SPEC(is_dynamic=True)
    )
    LLMTemplate.register_scheme("w_mxint8_a_mxint8", config=w_mxint8_a_mxint8)
    print("[INFO]: Registered quantization scheme 'w_mxint8_a_mxint8'")


def register_mx_fp8_dynamic(params: dict):
    mx_fp8_dynamic = QLayerConfig(weight=OCP_MXFP8_DYNAMIC_SPEC)
    LLMTemplate.register_scheme("mx_fp8_dynamic", config=mx_fp8_dynamic)
    print("[INFO]: Registered quantization scheme 'mx_fp8_dynamic'")


def register_w_bfp16(params: dict):
    w_bfp16 = QLayerConfig(weight=W_BFP16_SPEC)
    LLMTemplate.register_scheme("w_bfp16", config=w_bfp16)
    print("[INFO]: Registered quantization scheme 'w_bfp16'")


def register_w_bfp16_per_group_sym(params: dict):
    w_bfp16_per_group_sym = QLayerConfig(weight=BFP16_PER_GROUP_SYM_SPEC)
    LLMTemplate.register_scheme("w_bfp16_per_group_sym", config=w_bfp16_per_group_sym)
    print("[INFO]: Registered quantization scheme 'w_bfp16_per_group_sym'")


def register_w_fp4_a_fp4_scale_fp8(params: dict):
    w_fp4_a_fp4_scale_fp8 = QLayerConfig(
        input_tensors=FP4_PER_GROUP_FP8_PER_TENSOR_SCALE_SPEC_MIXED_DYNAMIC,
        weight=FP4_PER_GROUP_FP8_PER_TENSOR_SCALE_SPEC,
    )
    LLMTemplate.register_scheme("w_fp4_a_fp4_scale_fp8", config=w_fp4_a_fp4_scale_fp8)
    print("[INFO]: Registered quantization scheme 'w_fp4_a_fp4_scale_fp8'")


def register_w_fp4_per_group(params: dict):
    group_size = params.get("group_size", 128)
    scale_format = params.get("scale_format", "e4m3")
    w_fp4_per_group = QLayerConfig(weight=FP4_PER_GROUP_SYM_SPEC(group_size, scale_format, None, False))
    LLMTemplate.register_scheme("w_fp4_per_group", config=w_fp4_per_group)
    print("[INFO]: Registered quantization scheme 'w_fp4_per_group'")


def register_w_fp4_scale_fp8(params: dict):
    w_fp4_scale_fp8 = QLayerConfig(weight=FP4_PER_GROUP_FP8_PER_TENSOR_SCALE_SPEC)
    LLMTemplate.register_scheme("w_fp4_scale_fp8", config=w_fp4_scale_fp8)
    print("[INFO]: Registered quantization scheme 'w_fp4_scale_fp8'")


def register_w_fp6_e2m3_per_group_a_fp6_e2m3_per_group(params: dict):
    group_size = params.get("group_size", 128)
    scale_format = params.get("scale_format", "e4m3")
    w_fp6_e2m3_per_group_a_fp6_e2m3_per_group = QLayerConfig(
        input_tensors=FP6_E2M3_PER_GROUP_SYM_SPEC(group_size, scale_format, None, True),
        weight=FP6_E2M3_PER_GROUP_SYM_SPEC(group_size, scale_format, None, False),
    )
    LLMTemplate.register_scheme(
        "w_fp6_e2m3_per_group_a_fp6_e2m3_per_group", config=w_fp6_e2m3_per_group_a_fp6_e2m3_per_group
    )
    print("[INFO]: Registered quantization scheme 'w_fp6_e2m3_per_group_a_fp6_e2m3_per_group'")


def register_w_fp6_e3m2_per_group_a_fp6_e3m2_per_group(params: dict):
    group_size = params.get("group_size", 128)
    scale_format = params.get("scale_format", "e4m3")
    w_fp6_e3m2_per_group_a_fp6_e3m2_per_group = QLayerConfig(
        input_tensors=FP6_E3M2_PER_GROUP_SYM_SPEC(group_size, scale_format, None, True),
        weight=FP6_E3M2_PER_GROUP_SYM_SPEC(group_size, scale_format, None, False),
    )
    LLMTemplate.register_scheme(
        "w_fp6_e3m2_per_group_a_fp6_e3m2_per_group", config=w_fp6_e3m2_per_group_a_fp6_e3m2_per_group
    )
    print("[INFO]: Registered quantization scheme 'w_fp6_e3m2_per_group_a_fp6_e3m2_per_group'")


def register_w_fp8_a_fp8_o_fp8(params: dict):
    w_fp8_a_fp8_o_fp8 = QLayerConfig(
        input_tensors=FP8_PER_TENSOR_SPEC, weight=FP8_PER_TENSOR_SPEC, output_tensors=FP8_PER_TENSOR_SPEC
    )
    LLMTemplate.register_scheme("w_fp8_a_fp8_o_fp8", config=w_fp8_a_fp8_o_fp8)
    print("[INFO]: Registered quantization scheme 'w_fp8_a_fp8_o_fp8'")


def register_w_fp8_per_channel_sym(params: dict):
    w_fp8_per_channel_sym = QLayerConfig(
        input_tensors=FP8_PER_TENSOR_SPEC, output_tensors=FP8_PER_TENSOR_SPEC, weight=FP8_PER_CHANNEL_SPEC
    )
    LLMTemplate.register_scheme("w_fp8_per_channel_sym", config=w_fp8_per_channel_sym)
    print("[INFO]: Registered quantization scheme 'w_fp8_per_channel_sym'")


def register_w_fp8_per_channel_static_a_fp8_per_token_dynamic(params: dict):
    w_fp8_per_channel_static_a_fp8_per_token_dynamic = QLayerConfig(
        input_tensors=FP8_PER_TOKEN_DYNAMIC_SPEC, weight=FP8_PER_CHANNEL_SPEC
    )
    LLMTemplate.register_scheme(
        "w_fp8_per_channel_static_a_fp8_per_token_dynamic", config=w_fp8_per_channel_static_a_fp8_per_token_dynamic
    )
    print("[INFO]: Registered quantization scheme 'w_fp8_per_channel_static_a_fp8_per_token_dynamic'")


def register_w_int2_per_group_asym(params: dict):
    group_size = params.get("group_size", 128)
    w_int2_per_group_asym = QLayerConfig(weight=INT2_PER_GROUP_ASYM_SPEC(group_size=group_size))
    LLMTemplate.register_scheme("w_int2_per_group_asym", config=w_int2_per_group_asym)
    print("[INFO]: Registered quantization scheme 'w_int2_per_group_asym'")


def register_w_int3_per_group_asym(params: dict):
    group_size = params.get("group_size", 128)
    w_int3_per_group_asym = QLayerConfig(weight=INT3_PER_GROUP_ASYM_SPEC(group_size=group_size))
    LLMTemplate.register_scheme("w_int3_per_group_asym", config=w_int3_per_group_asym)
    print("[INFO]: Registered quantization scheme 'w_int3_per_group_asym'")


def register_w_int3_per_channel_asym(params: dict):
    w_int3_per_channel_asym = QLayerConfig(weight=INT3_PER_CHANNEL_ASYM_SPEC)
    LLMTemplate.register_scheme("w_int3_per_channel_asym", config=w_int3_per_channel_asym)
    print("[INFO]: Registered quantization scheme 'w_int3_per_channel_asym'")


def register_w_int4_per_channel_asym(params: dict):
    w_int4_per_channel_asym = QLayerConfig(weight=INT4_PER_CHANNEL_ASYM_SPEC)
    LLMTemplate.register_scheme("w_int4_per_channel_asym", config=w_int4_per_channel_asym)
    print("[INFO]: Registered quantization scheme 'w_int4_per_channel_asym'")


def register_w_int4_per_channel_sym(params: dict):
    w_int4_per_channel_sym = QLayerConfig(weight=INT4_PER_CHANNEL_SPEC)
    LLMTemplate.register_scheme("w_int4_per_channel_sym", config=w_int4_per_channel_sym)
    print("[INFO]: Registered quantization scheme 'w_int4_per_channel_sym'")


def register_w_int4_per_group_asym(params: dict):
    group_size = params.get("group_size", 128)
    w_int4_per_group_asym = QLayerConfig(weight=INT4_PER_GROUP_ASYM_SPEC(group_size=group_size))
    LLMTemplate.register_scheme("w_int4_per_group_asym", config=w_int4_per_group_asym)
    print("[INFO]: Registered quantization scheme 'w_int4_per_group_asym'")


def register_w_int8_a_int8_per_tensor_sym_dynamic(params: dict):
    w_int8_a_int8_per_tensor_sym_dynamic = QLayerConfig(
        input_tensors=INT8_PER_TENSOR_DYNAMIC_SPEC, weight=INT8_PER_TENSOR_DYNAMIC_SPEC
    )
    LLMTemplate.register_scheme("w_int8_a_int8_per_tensor_sym_dynamic", config=w_int8_a_int8_per_tensor_sym_dynamic)
    print("[INFO]: Registered quantization scheme 'w_int8_a_int8_per_tensor_sym_dynamic'")


def register_w_int8_a_int8_per_token_dynamic(params: dict):
    w_int8_a_int8_per_token_dynamic = QLayerConfig(
        input_tensors=INT8_PER_TOKEN_DYNAMIC_SPEC, weight=INT8_PER_CHANNEL_SPEC
    )
    LLMTemplate.register_scheme("w_int8_a_int8_per_token_dynamic", config=w_int8_a_int8_per_token_dynamic)
    print("[INFO]: Registered quantization scheme 'w_int8_a_int8_per_token_dynamic'")


def register_w_int8_per_channel_a_int8_per_tensor_sym(params: dict):
    w_int8_per_channel_a_int8_per_tensor_sym = QLayerConfig(
        input_tensors=INT8_PER_TENSOR_SPEC, weight=INT8_PER_CHANNEL_SPEC
    )
    LLMTemplate.register_scheme(
        "w_int8_per_channel_a_int8_per_tensor_sym", config=w_int8_per_channel_a_int8_per_tensor_sym
    )
    print("[INFO]: Registered quantization scheme 'w_int8_per_channel_a_int8_per_tensor_sym'")


def register_w_int8_per_channel_a_int8_per_tensor_sym_dynamic(params: dict):
    w_int8_per_channel_a_int8_per_tensor_sym_dynamic = QLayerConfig(
        input_tensors=INT8_PER_TENSOR_DYNAMIC_SPEC, weight=INT8_PER_CHANNEL_SPEC
    )
    LLMTemplate.register_scheme(
        "w_int8_per_channel_a_int8_per_tensor_sym_dynamic", config=w_int8_per_channel_a_int8_per_tensor_sym_dynamic
    )
    print("[INFO]: Registered quantization scheme 'w_int8_per_channel_a_int8_per_tensor_sym_dynamic'")


def register_w_int8_per_group_sym(params: dict):
    group_size = params.get("group_size", 128)
    w_int8_per_group_sym = QLayerConfig(weight=INT8_PER_GROUP_SYM_SPEC(group_size=group_size))
    LLMTemplate.register_scheme("w_int8_per_group_sym", config=w_int8_per_group_sym)
    print("[INFO]: Registered quantization scheme 'w_int8_per_group_sym'")


def register_w_int8_per_tensor_mse(params: dict):
    w_int8_per_tensor_mse = QLayerConfig(input_tensors=INT8_PER_TENSOR_SPEC, weight=INT8_PER_TENSOR_MSE_SPEC)
    LLMTemplate.register_scheme("w_int8_per_tensor_mse", config=w_int8_per_tensor_mse)
    print("[INFO]: Registered quantization scheme 'w_int8_per_tensor_mse'")


def register_w_int8_per_tensor_percentile(params: dict):
    w_int8_per_tensor_percentile = QLayerConfig(
        input_tensors=INT8_PER_TENSOR_SPEC, weight=INT8_PER_TENSOR_PERCENTILE_SPEC
    )
    LLMTemplate.register_scheme("w_int8_per_tensor_percentile", config=w_int8_per_tensor_percentile)
    print("[INFO]: Registered quantization scheme 'w_int8_per_tensor_percentile'")


def register_w_int8_per_tensor_sym(params: dict):
    w_int8_per_tensor_sym = QLayerConfig(weight=INT8_PER_TENSOR_SPEC)
    LLMTemplate.register_scheme("w_int8_per_tensor_sym", config=w_int8_per_tensor_sym)
    print("[INFO]: Registered quantization scheme 'w_int8_per_tensor_sym'")


def register_w_uint4_a_bfloat16_per_group_asym(params: dict):
    group_size = params.get("group_size", 128)
    w_uint4_a_bfloat16_per_group_asym = QLayerConfig(
        input_tensors=BFLOAT16_SPEC, weight=UINT4_PER_GROUP_ASYM_SPEC(group_size=group_size)
    )
    LLMTemplate.register_scheme("w_uint4_a_bfloat16_per_group_asym", config=w_uint4_a_bfloat16_per_group_asym)
    print("[INFO]: Registered quantization scheme 'w_uint4_a_bfloat16_per_group_asym'")


def register_w_uint4_a_uint4_per_channel(params: dict):
    w_uint4_a_uint4_per_channel = QLayerConfig(
        input_tensors=UINT4_PER_CHANNEL_ASYM_SPEC, weight=UINT4_PER_CHANNEL_ASYM_SPEC
    )
    LLMTemplate.register_scheme("w_uint4_a_uint4_per_channel", config=w_uint4_a_uint4_per_channel)
    print("[INFO]: Registered quantization scheme 'w_uint4_a_uint4_per_channel'")


def register_w_uint4_per_token_a_uint4_per_channel(params: dict):
    w_uint4_per_token_a_uint4_per_channel = QLayerConfig(
        input_tensors=UINT4_PER_TOKEN_ASYM_DYNAMIC_SPEC, weight=UINT4_PER_CHANNEL_ASYM_SPEC
    )
    LLMTemplate.register_scheme("w_uint4_per_token_a_uint4_per_channel", config=w_uint4_per_token_a_uint4_per_channel)
    print("[INFO]: Registered quantization scheme 'w_uint4_per_token_a_uint4_per_channel'")


def register_w_uint4_per_channel_a_int8_per_tensor(params: dict):
    w_uint4_per_channel_a_int8_per_tensor = QLayerConfig(
        input_tensors=INT8_PER_TENSOR_SPEC, weight=UINT4_PER_CHANNEL_SYM_SPEC
    )
    LLMTemplate.register_scheme("w_uint4_per_channel_a_int8_per_tensor", config=w_uint4_per_channel_a_int8_per_tensor)
    print("[INFO]: Registered quantization scheme 'w_uint4_per_channel_a_int8_per_tensor'")


def register_w_uint4_per_channel_asym(params: dict):
    w_uint4_per_channel_asym = QLayerConfig(weight=UINT4_PER_CHANNEL_ASYM_SPEC)
    LLMTemplate.register_scheme("w_uint4_per_channel_asym", config=w_uint4_per_channel_asym)
    print("[INFO]: Registered quantization scheme 'w_uint4_per_channel_asym'")


def register_w_uint4_per_channel_sym(params: dict):
    w_uint4_per_channel_sym = QLayerConfig(weight=UINT4_PER_CHANNEL_SYM_SPEC)
    LLMTemplate.register_scheme("w_uint4_per_channel_sym", config=w_uint4_per_channel_sym)
    print("[INFO]: Registered quantization scheme 'w_uint4_per_channel_sym'")


def register_w_uint4_per_group_a_int8_per_tensor(params: dict):
    group_size = params.get("group_size", 128)
    w_uint4_per_group_a_int8_per_tensor = QLayerConfig(
        input_tensors=INT8_PER_TENSOR_SPEC, weight=UINT4_PER_GROUP_SYM_SPEC(group_size=group_size)
    )
    LLMTemplate.register_scheme("w_uint4_per_group_a_int8_per_tensor", config=w_uint4_per_group_a_int8_per_tensor)
    print("[INFO]: Registered quantization scheme 'w_uint4_per_group_a_int8_per_tensor'")


def register_w_uint4_per_group_sym(params: dict):
    group_size = params.get("group_size", 128)
    w_uint4_per_group_sym = QLayerConfig(weight=UINT4_PER_GROUP_SYM_SPEC(group_size=group_size))
    LLMTemplate.register_scheme("w_uint4_per_group_sym", config=w_uint4_per_group_sym)
    print("[INFO]: Registered quantization scheme 'w_uint4_per_group_sym'")


def register_w_uint4_per_token_a_int8_per_channel(params: dict):
    w_uint4_per_token_a_int8_per_channel = QLayerConfig(
        input_tensors=INT8_PER_TOKEN_DYNAMIC_SPEC, weight=UINT4_PER_CHANNEL_ASYM_SPEC
    )
    LLMTemplate.register_scheme("w_uint4_per_token_a_int8_per_channel", config=w_uint4_per_token_a_int8_per_channel)
    print("[INFO]: Registered quantization scheme 'w_uint4_per_token_a_int8_per_channel'")


def register_w_uint8_a_uint8_per_tensor_asym(params: dict):
    w_uint8_a_uint8_per_tensor_asym = QLayerConfig(input_tensors=UINT8_PER_TENSOR_ASPEC, weight=UINT8_PER_TENSOR_ASPEC)
    LLMTemplate.register_scheme("w_uint8_a_uint8_per_tensor_asym", config=w_uint8_a_uint8_per_tensor_asym)
    print("[INFO]: Registered quantization scheme 'w_uint8_a_uint8_per_tensor_asym'")


def register_w_uint8_per_group_asym(params: dict):
    group_size = params.get("group_size", 128)
    w_uint8_per_group_asym = QLayerConfig(weight=UINT8_PER_GROUP_ASYM_SPEC(group_size=group_size))
    LLMTemplate.register_scheme("w_uint8_per_group_asym", config=w_uint8_per_group_asym)
    print("[INFO]: Registered quantization scheme 'w_uint8_per_group_asym'")


def register_w_uint8_per_tensor_mse(params: dict):
    w_uint8_per_tensor_mse = QLayerConfig(input_tensors=UINT8_PER_TENSOR_SPEC, weight=UINT8_PER_TENSOR_MSE_SPEC)
    LLMTemplate.register_scheme("w_uint8_per_tensor_mse", config=w_uint8_per_tensor_mse)
    print("[INFO]: Registered quantization scheme 'w_uint8_per_tensor_mse'")


def register_w_uint8_per_tensor_percentile(params: dict):
    w_uint8_per_tensor_percentile = QLayerConfig(
        input_tensors=UINT8_PER_TENSOR_SPEC, weight=UINT8_PER_TENSOR_PERCENTILE_SPEC
    )
    LLMTemplate.register_scheme("w_uint8_per_tensor_percentile", config=w_uint8_per_tensor_percentile)
    print("[INFO]: Registered quantization scheme 'w_uint8_per_tensor_percentile'")


def register_w_fp8_per_tensor_sym_a_fp8_per_tensor_sym_dynamic(params: dict):
    w_fp8_per_tensor_sym_a_fp8_per_tensor_sym_dynamic = QLayerConfig(
        input_tensors=FP8_PER_TENSOR_SPEC_DYNAMIC, weight=FP8_PER_TENSOR_SPEC
    )
    LLMTemplate.register_scheme(
        "w_fp8_per_tensor_sym_a_fp8_per_tensor_sym_dynamic", config=w_fp8_per_tensor_sym_a_fp8_per_tensor_sym_dynamic
    )
    print("[INFO]: Registered quantization scheme 'w_fp8_per_tensor_sym_a_fp8_per_tensor_sym_dynamic'")


SCHEME_REGISTRARS = {
    # OCP_MX_QUANT_SCHEME
    "w_mx6": register_w_mx6,
    "w_mxfp4": register_w_mxfp4,
    "w_mxfp4_a_mxfp6_e3m2": register_w_mxfp4_a_mxfp6_e3m2,
    "w_mxfp4_a_mxfp6_e2m3": register_w_mxfp4_a_mxfp6_e2m3,
    "w_mxfp4_a_mxfp8": register_w_mxfp4_a_mxfp8,
    "w_mxfp4_a_fp8_per_tensor": register_w_mxfp4_a_fp8_per_tensor,
    "w_mxfp4_diffs": register_w_mxfp4_diffs,
    "w_mxfp6_e2m3": register_w_mxfp6_e2m3,
    "w_mxfp6_e3m2": register_w_mxfp6_e3m2,
    "w_mxfp8": register_w_mxfp8,
    "w_mxfp8_a_mxfp8": register_w_mxfp8_a_mxfp8,
    "w_mxint8": register_w_mxint8,
    "w_mxint8_a_mxint8": register_w_mxint8_a_mxint8,
    "mx_fp8_dynamic": register_mx_fp8_dynamic,
    # Other quant schemes
    "w_bfp16": register_w_bfp16,
    "w_bfp16_per_group_sym": register_w_bfp16_per_group_sym,
    "w_fp4_a_fp4_scale_fp8": register_w_fp4_a_fp4_scale_fp8,
    "w_fp4_per_group": register_w_fp4_per_group,
    "w_fp4_scale_fp8": register_w_fp4_scale_fp8,
    "w_fp6_e2m3_per_group_a_fp6_e2m3_per_group": register_w_fp6_e2m3_per_group_a_fp6_e2m3_per_group,
    "w_fp6_e3m2_per_group_a_fp6_e3m2_per_group": register_w_fp6_e3m2_per_group_a_fp6_e3m2_per_group,
    "w_fp8_a_fp8_o_fp8": register_w_fp8_a_fp8_o_fp8,
    "w_fp8_per_channel_sym": register_w_fp8_per_channel_sym,
    "w_fp8_per_channel_static_a_fp8_per_token_dynamic": register_w_fp8_per_channel_static_a_fp8_per_token_dynamic,
    "w_int2_per_group_asym": register_w_int2_per_group_asym,
    "w_int3_per_group_asym": register_w_int3_per_group_asym,
    "w_int3_per_channel_asym": register_w_int3_per_channel_asym,
    "w_int4_per_channel_asym": register_w_int4_per_channel_asym,
    "w_int4_per_channel_sym": register_w_int4_per_channel_sym,
    "w_int4_per_group_asym": register_w_int4_per_group_asym,
    "w_int8_a_int8_per_tensor_sym_dynamic": register_w_int8_a_int8_per_tensor_sym_dynamic,
    "w_int8_a_int8_per_token_dynamic": register_w_int8_a_int8_per_token_dynamic,
    "w_int8_per_channel_a_int8_per_tensor_sym": register_w_int8_per_channel_a_int8_per_tensor_sym,
    "w_int8_per_channel_a_int8_per_tensor_sym_dynamic": register_w_int8_per_channel_a_int8_per_tensor_sym_dynamic,
    "w_int8_per_group_sym": register_w_int8_per_group_sym,
    "w_int8_per_tensor_mse": register_w_int8_per_tensor_mse,
    "w_int8_per_tensor_percentile": register_w_int8_per_tensor_percentile,
    "w_int8_per_tensor_sym": register_w_int8_per_tensor_sym,
    "w_uint4_a_bfloat16_per_group_asym": register_w_uint4_a_bfloat16_per_group_asym,
    "w_uint4_a_uint4_per_channel": register_w_uint4_a_uint4_per_channel,
    "w_uint4_per_token_a_uint4_per_channel": register_w_uint4_per_token_a_uint4_per_channel,
    "w_uint4_per_channel_a_int8_per_tensor": register_w_uint4_per_channel_a_int8_per_tensor,
    "w_uint4_per_channel_asym": register_w_uint4_per_channel_asym,
    "w_uint4_per_channel_sym": register_w_uint4_per_channel_sym,
    "w_uint4_per_group_a_int8_per_tensor": register_w_uint4_per_group_a_int8_per_tensor,
    "w_uint4_per_group_sym": register_w_uint4_per_group_sym,
    "w_uint4_per_token_a_int8_per_channel": register_w_uint4_per_token_a_int8_per_channel,
    "w_uint8_a_uint8_per_tensor_asym": register_w_uint8_a_uint8_per_tensor_asym,
    "w_uint8_per_group_asym": register_w_uint8_per_group_asym,
    "w_uint8_per_tensor_mse": register_w_uint8_per_tensor_mse,
    "w_uint8_per_tensor_percentile": register_w_uint8_per_tensor_percentile,
    "w_fp8_per_tensor_sym_a_fp8_per_tensor_sym_dynamic": register_w_fp8_per_tensor_sym_a_fp8_per_tensor_sym_dynamic,
}


def parse_params_to_namespace(params_str: str):
    items = params_str.strip().split()
    result = {}
    i = 0
    while i < len(items):
        if items[i].startswith("--"):
            key = items[i][2:]
            if i + 1 >= len(items) or items[i + 1].startswith("--"):
                value = True
            else:
                value = items[i + 1]
                if value.isdigit():
                    value = int(value)
                elif value.lower() in ("true", "false"):
                    value = value.lower() == "true"
                i += 1
            result[key] = value
        i += 1
    return SimpleNamespace(**result)


def register_from_params(params_str: str):
    params = parse_params_to_namespace(params_str)
    quant_scheme = getattr(params, "quant_scheme", None)

    if not quant_scheme:
        if getattr(params, "skip_quantization", False):
            print("[INFO] skip_quantization specified, skipping registration")
            return
        raise ValueError("params must include 'quant_scheme' key")

    if quant_scheme in LLMTemplate.get_supported_schemes():
        print(f"[INFO] Quant scheme '{quant_scheme}' already exists, skipping registration.")
        return

    if quant_scheme not in SCHEME_REGISTRARS:
        raise ValueError(f"Unsupported quantization scheme: {quant_scheme}")

    SCHEME_REGISTRARS[quant_scheme](vars(params))
