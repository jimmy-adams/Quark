#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import sys
import os
import json
import argparse
from dataclasses import replace
from typing import Dict

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from llm_utils.model_preparation import MODEL_NAME_KV_LAYERS_MAP, MODEL_NAME_EXCLUDE_LAYERS_MAP

from quark.torch.quantization import Config, QuantizationConfig, AWQConfig, AutoSmoothQuantConfig, SmoothQuantConfig, GPTQConfig, FP8E4M3PerTensorSpec, \
    Int4PerTensorSpec, Int4PerChannelSpec, Int8PerChannelSpec, Int4PerGroupSpec, Uint4PerGroupSpec, Int8PerTensorSpec, \
    Uint8PerTensorSpec, Int8PerGroupSpec, Uint8PerGroupSpec, MXSpec, BFP16Spec, MX6Spec, Float16Spec, Bfloat16Spec, \
    FP8E4M3PerChannelSpec, Uint4PerChannelSpec
from quark.torch.export import ExporterConfig, JsonExporterConfig, OnnxExporterConfig

'''
Instructions for Setting Up Quark Quantization Configuration:
Step 1: Configure `QuantizationSpec` for torch.Tensors. Specify attributes such as dtype, observer_method, etc.
Step 2: Establish `QuantizationConfig` for nn.Module. Define the QuantizationSpec of input_tensors, output_tensors, weight, and bias.
Step 3: Set up the overall `Config` for the model. This includes:
        - global_quant_config (required)
        - layer_type_quant_config
        - layer_quant_config
        - exclude
        - pre_quant_opt_config
        - algo_config
        - quant_mode
'''

# Step 1: Configure `DataTypeSpec` for torch.Tensors. Specify attributes such as dtype, observer_method, etc.

FLOAT16_SPEC = Float16Spec().to_quantization_spec()

BFLOAT16_SPEC = Bfloat16Spec().to_quantization_spec()

FP8_PER_TENSOR_SPEC = FP8E4M3PerTensorSpec(observer_method="min_max",
                                           is_dynamic=False).to_quantization_spec()

INT4_PER_TENSER_SPEC = Int4PerTensorSpec(observer_method="min_max",
                                         symmetric=True,
                                         scale_type="float",
                                         round_method="half_even",
                                         is_dynamic=False).to_quantization_spec()

INT4_PER_CHANNEL_SPEC = Int4PerChannelSpec(symmetric=True,
                                           scale_type="float",
                                           round_method="half_even",
                                           ch_axis=0,
                                           is_dynamic=False).to_quantization_spec()

INT8_PER_CHANNEL_SPEC = Int8PerChannelSpec(symmetric=True,
                                           scale_type="float",
                                           round_method="half_even",
                                           ch_axis=0,
                                           is_dynamic=False).to_quantization_spec()

INT4_PER_GROUP_SYM_SPEC = Int4PerGroupSpec(symmetric=True,
                                           scale_type="float",
                                           round_method="half_even",
                                           ch_axis=1,
                                           is_dynamic=False,
                                           group_size=128).to_quantization_spec()

UINT4_PER_GROUP_ASYM_SPEC = Uint4PerGroupSpec(symmetric=False,
                                              scale_type="float",
                                              round_method="half_even",
                                              ch_axis=1,
                                              is_dynamic=False,
                                              group_size=128).to_quantization_spec()

INT8_PER_TENSER_SPEC = Int8PerTensorSpec(observer_method="min_max",
                                         symmetric=True,
                                         scale_type="float",
                                         round_method="half_even",
                                         is_dynamic=False).to_quantization_spec()

UINT8_PER_TENSER_ASPEC = Uint8PerTensorSpec(observer_method="min_max",
                                            symmetric=False,
                                            scale_type="float",
                                            round_method="half_even",
                                            is_dynamic=False).to_quantization_spec()

INT8_PER_TOKEN_DYNAMIC_SPEC = Int8PerChannelSpec(symmetric=True,
                                                 scale_type="float",
                                                 round_method="half_even",
                                                 ch_axis=1,
                                                 is_dynamic=True).to_quantization_spec()

INT8_PER_TENSER_DYNAMIC_SPEC = Int8PerTensorSpec(observer_method="min_max",
                                                 symmetric=True,
                                                 scale_type="float",
                                                 round_method="half_even",
                                                 is_dynamic=True).to_quantization_spec()

INT8_PER_GROUP_SYM_SPEC = Int8PerGroupSpec(symmetric=True,
                                           scale_type="float",
                                           round_method="half_even",
                                           ch_axis=1,
                                           is_dynamic=False,
                                           group_size=128).to_quantization_spec()

UINT8_PER_GROUP_ASYM_SPEC = Uint8PerGroupSpec(symmetric=False,
                                              scale_type="float",
                                              round_method="half_even",
                                              ch_axis=1,
                                              is_dynamic=False,
                                              group_size=128).to_quantization_spec()

W_MX_FP8_SPEC = MXSpec(mx_element_dtype="fp8_e4m3",
                       ch_axis=-1,
                       block_size=32,
                       is_dynamic=False).to_quantization_spec()

A_MX_FP8_SPEC = MXSpec(mx_element_dtype="fp8_e4m3",
                       ch_axis=-1,
                       block_size=32,
                       is_dynamic=True).to_quantization_spec()

W_BFP16_SPEC = BFP16Spec(is_dynamic=False, ch_axis=-1).to_quantization_spec()

A_BFP16_SPEC = BFP16Spec(is_dynamic=True, ch_axis=-1).to_quantization_spec()

W_MX6_SPEC = MX6Spec(ch_axis=-1, block_size=32, is_dynamic=False).to_quantization_spec()

A_MX6_SPEC = MX6Spec(ch_axis=-1, block_size=32, is_dynamic=True).to_quantization_spec()

# from rls
UINT8_PER_TENSER_SPEC = Uint8PerTensorSpec(observer_method="min_max",
                                           symmetric=True,
                                           scale_type="float",
                                           round_method="half_even",
                                           is_dynamic=False).to_quantization_spec()

FP8_PER_CHANNEL_SPEC = FP8E4M3PerChannelSpec(is_dynamic=False, ch_axis=0).to_quantization_spec()

INT4_PER_CHANNEL_ASYM_SPEC = Int4PerChannelSpec(symmetric=False,
                                                scale_type="float",
                                                round_method="half_even",
                                                ch_axis=0,
                                                is_dynamic=False).to_quantization_spec()

INT4_PER_GROUP_ASYM_SPEC = Int4PerGroupSpec(symmetric=False,
                                            scale_type="float",
                                            round_method="half_even",
                                            ch_axis=1,
                                            is_dynamic=False,
                                            group_size=128).to_quantization_spec()

UINT4_PER_GROUP_SYM_SPEC = Uint4PerGroupSpec(symmetric=True,
                                             scale_type="float",
                                             round_method="half_even",
                                             ch_axis=1,
                                             is_dynamic=False,
                                             group_size=128).to_quantization_spec()

UINT4_PER_CHANNEL_SYM_SPEC = Uint4PerChannelSpec(symmetric=True,
                                                 scale_type="float",
                                                 round_method="half_even",
                                                 ch_axis=0,
                                                 is_dynamic=False).to_quantization_spec()

UINT4_PER_CHANNEL_ASYM_SPEC = Uint4PerChannelSpec(symmetric=False,
                                                  scale_type="float",
                                                  round_method="half_even",
                                                  ch_axis=0,
                                                  is_dynamic=False).to_quantization_spec()

INT8_PER_TENSER_PERCENTILE_SPEC = Int8PerTensorSpec(observer_method="percentile",
                                                    symmetric=True,
                                                    scale_type="float",
                                                    round_method="half_even",
                                                    is_dynamic=False).to_quantization_spec()

INT8_PER_TENSER_MSE_SPEC = Int8PerTensorSpec(observer_method="MSE",
                                             symmetric=True,
                                             scale_type="float",
                                             round_method="half_even",
                                             is_dynamic=False).to_quantization_spec()

UINT8_PER_TENSER_PERCENTILE_SPEC = Uint8PerTensorSpec(observer_method="percentile",
                                                      symmetric=True,
                                                      scale_type="float",
                                                      round_method="half_even",
                                                      is_dynamic=False).to_quantization_spec()

UINT8_PER_TENSER_MSE_SPEC = Uint8PerTensorSpec(observer_method="MSE",
                                               symmetric=True,
                                               scale_type="float",
                                               round_method="half_even",
                                               is_dynamic=False).to_quantization_spec()

MX_FP4_PER_GROUP_SYM_SPEC = MXSpec(mx_element_dtype="fp4",
                                   ch_axis=-1,
                                   block_size=32,
                                   is_dynamic=True).to_quantization_spec()

MX_FP6_E2M3_PER_GROUP_SYM_SPEC = MXSpec(mx_element_dtype="fp6_e2m3",
                                        ch_axis=-1,
                                        block_size=32,
                                        is_dynamic=True).to_quantization_spec()

MX_FP6_E3M2_PER_GROUP_SYM_SPEC = MXSpec(mx_element_dtype="fp6_e3m2",
                                        ch_axis=-1,
                                        block_size=32,
                                        is_dynamic=True).to_quantization_spec()

MX_INT8_PER_GROUP_SYM_SPEC = MXSpec(mx_element_dtype="int8",
                                    ch_axis=-1,
                                    block_size=32,
                                    is_dynamic=True).to_quantization_spec()

BFP16_PER_GROUP_SYM_SPEC = BFP16Spec(is_dynamic=True, ch_axis=-1).to_quantization_spec()


# Step 2: Establish `QuantizationConfig` for nn.Module. Define the QuantizationSpec of input_tensors, output_tensors, weight, and bias.

# Float16 config
FLOAT16_CONFIG = QuantizationConfig(input_tensors=FLOAT16_SPEC, weight=FLOAT16_SPEC)

# Fp8(e4m3) config
W_FP8_A_FP8_PER_TENSOR_CONFIG = QuantizationConfig(input_tensors=FP8_PER_TENSOR_SPEC, weight=FP8_PER_TENSOR_SPEC)

W_FP8_A_FP8_OFP8_PER_TENSOR_CONFIG = QuantizationConfig(input_tensors=FP8_PER_TENSOR_SPEC,
                                                        weight=FP8_PER_TENSOR_SPEC,
                                                        output_tensors=FP8_PER_TENSOR_SPEC)

# Int per tensor config
W_INT4_PER_TENSOR_CONFIG = QuantizationConfig(weight=INT4_PER_TENSER_SPEC)

W_INT8_PER_TENSOR_CONFIG = QuantizationConfig(weight=INT8_PER_TENSER_SPEC)

W_INT8_A_INT8_PER_TENSOR_CONFIG = QuantizationConfig(input_tensors=INT8_PER_TENSER_SPEC, weight=INT8_PER_TENSER_SPEC)

W_UINT8_A_UINT8_PER_TENSOR_CONFIG = QuantizationConfig(input_tensors=UINT8_PER_TENSER_ASPEC,
                                                       weight=UINT8_PER_TENSER_ASPEC)

W_INT8_A_INT8_PER_TENSOR_DYNAMIC_CONFIG = QuantizationConfig(input_tensors=INT8_PER_TENSER_DYNAMIC_SPEC,
                                                             weight=INT8_PER_TENSER_DYNAMIC_SPEC)

# Int per Channel Config
W_INT4_PER_CHANNEL_CONFIG = QuantizationConfig(weight=INT4_PER_CHANNEL_SPEC)
W_INT8_PER_CHANNEL_CONFIG = QuantizationConfig(weight=INT8_PER_CHANNEL_SPEC)

W_INT8_PER_CHANNEL_A_INT8_PER_TENSOR_CONFIG = QuantizationConfig(input_tensors=INT8_PER_TENSER_SPEC,
                                                                 weight=INT8_PER_CHANNEL_SPEC)

# Int per Group Config
W_INT4_PER_GROUP_SYM_CONFIG = QuantizationConfig(weight=INT4_PER_GROUP_SYM_SPEC)

W_UINT4_PER_GROUP_CONFIG = QuantizationConfig(weight=UINT4_PER_GROUP_ASYM_SPEC)

W_UINT4_A_BFLOAT16_PER_GROUP_CONFIG = QuantizationConfig(input_tensors=BFLOAT16_SPEC, weight=UINT4_PER_GROUP_ASYM_SPEC)

W_INT8_PER_GROUP_CONFIG = QuantizationConfig(weight=INT8_PER_GROUP_SYM_SPEC)

W_UINT8_PER_GROUP_CONFIG = QuantizationConfig(weight=UINT8_PER_GROUP_ASYM_SPEC)

W_MX_FP8_CONFIG = QuantizationConfig(weight=W_MX_FP8_SPEC)
W_MX_FP8_A_MX_FP8_CONFIG = QuantizationConfig(weight=W_MX_FP8_SPEC, input_tensors=A_MX_FP8_SPEC)

W_INT8_A_INT8_PER_TOKEN_DYNAMIC_CONFIG = QuantizationConfig(input_tensors=INT8_PER_TOKEN_DYNAMIC_SPEC,
                                                            weight=INT8_PER_CHANNEL_SPEC)

W_BFP16_CONFIG = QuantizationConfig(weight=W_BFP16_SPEC)
W_BFP16_A_BFP16_CONFIG = QuantizationConfig(input_tensors=A_BFP16_SPEC, weight=W_BFP16_SPEC)

W_MX6_CONFIG = QuantizationConfig(weight=W_MX6_SPEC)
W_MX6_A_MX6_CONFIG = QuantizationConfig(input_tensors=A_MX6_SPEC,
                                        weight=W_MX6_SPEC)

# from rls
W_UINT4_PER_CHANNEL_A_INT8_PER_TENSOR_CONFIG = QuantizationConfig(input_tensors=INT8_PER_TENSER_SPEC, weight=UINT4_PER_CHANNEL_SYM_SPEC)
W_UINT4_PER_GROUP_A_INT8_PER_TENSOR_CONFIG = QuantizationConfig(input_tensors=INT8_PER_TENSER_SPEC, weight=UINT4_PER_GROUP_SYM_SPEC)
W_FP8_A_FP8_O_FP8_PER_CHANNEL_SYM_CONFIG = QuantizationConfig(input_tensors=FP8_PER_TENSOR_SPEC, output_tensors=FP8_PER_TENSOR_SPEC, weight=FP8_PER_CHANNEL_SPEC)
W_INT8_A_INT8_PER_TENSER_PERCENTILE_CONFIG = QuantizationConfig(input_tensors=INT8_PER_TENSER_SPEC, weight=INT8_PER_TENSER_PERCENTILE_SPEC)
W_INT8_A_INT8_PER_TENSER_MSE_CONFIG = QuantizationConfig(input_tensors=INT8_PER_TENSER_SPEC, weight=INT8_PER_TENSER_MSE_SPEC)
W_UINT8_A_UINT8_PER_TENSER_PERCENTILE_CONFIG = QuantizationConfig(input_tensors=UINT8_PER_TENSER_SPEC, weight=UINT8_PER_TENSER_PERCENTILE_SPEC)
W_UINT8_A_UINT8_PER_TENSER_MSE_CONFIG = QuantizationConfig(input_tensors=UINT8_PER_TENSER_SPEC, weight=UINT8_PER_TENSER_MSE_SPEC)
W_UINT4_PER_CHANNEL_SYM_CONFIG = QuantizationConfig(weight=UINT4_PER_CHANNEL_SYM_SPEC)
W_UINT4_PER_CHANNEL_ASYM_CONFIG = QuantizationConfig(weight=UINT4_PER_CHANNEL_ASYM_SPEC)
W_UINT4_PER_GROUP_SYM_CONFIG = QuantizationConfig(weight=UINT4_PER_GROUP_ASYM_SPEC)
W_INT4_PER_CHANNEL_ASYM_CONFIG = QuantizationConfig(weight=INT4_PER_CHANNEL_ASYM_SPEC)
W_INT4_PER_GROUP_ASYM_CONFIG = QuantizationConfig(weight=INT4_PER_GROUP_ASYM_SPEC)
W_MX_FP4_PER_GROUP_SYM_CONFIG = QuantizationConfig(weight=MX_FP4_PER_GROUP_SYM_SPEC)
W_MX_FP6_E2M3_PER_GROUP_SYM_CONFIG = QuantizationConfig(weight=MX_FP6_E2M3_PER_GROUP_SYM_SPEC)
W_MX_FP6_E3M2_PER_GROUP_SYM_CONFIG = QuantizationConfig(weight=MX_FP6_E3M2_PER_GROUP_SYM_SPEC)
W_MX_INT8_PER_GROUP_SYM_CONFIG = QuantizationConfig(weight=MX_INT8_PER_GROUP_SYM_SPEC)
W_BFP16_PER_GROUP_SYM_CONFIG = QuantizationConfig(weight=BFP16_PER_GROUP_SYM_SPEC)


# Step 3: Set up the overall `Config` for the model.

def get_config(args: argparse.Namespace, model_type: str) -> Config:

    # Set up `Config` with `global_quant_config`(required).
    quant_config = None
    if args.quant_scheme == 'w_fp8_a_fp8':
        quant_config = Config(global_quant_config=W_FP8_A_FP8_PER_TENSOR_CONFIG)
    elif args.quant_scheme == 'w_fp8_a_fp8_o_fp8':
        quant_config = Config(global_quant_config=W_FP8_A_FP8_OFP8_PER_TENSOR_CONFIG)
    elif args.quant_scheme == 'w_int4_per_tensor':
        quant_config = Config(global_quant_config=W_INT4_PER_TENSOR_CONFIG)
    elif args.quant_scheme == 'w_int4_per_channel_sym':
        quant_config = Config(global_quant_config=W_INT4_PER_CHANNEL_CONFIG, )
    elif args.quant_scheme == 'w_int4_per_group_sym':
        quant_config = Config(global_quant_config=W_INT4_PER_GROUP_SYM_CONFIG, )
        quant_config.global_quant_config.weight = replace(quant_config.global_quant_config.weight,
                                                          group_size=args.group_size)
    elif args.quant_scheme == 'w_uint4_per_group_asym':
        quant_config = Config(global_quant_config=W_UINT4_PER_GROUP_CONFIG)
        quant_config.global_quant_config.weight = replace(quant_config.global_quant_config.weight,
                                                          group_size=args.group_size)
    elif args.quant_scheme == 'w_uint4_a_bfloat16_per_group_asym':
        quant_config = Config(global_quant_config=W_UINT4_A_BFLOAT16_PER_GROUP_CONFIG)
        quant_config.global_quant_config.weight = replace(quant_config.global_quant_config.weight,
                                                          group_size=args.group_size)
    elif args.quant_scheme == 'w_int8_per_tensor_sym':
        quant_config = Config(global_quant_config=W_INT8_PER_TENSOR_CONFIG)
    elif args.quant_scheme == 'w_int8_per_group_sym':
        quant_config = Config(global_quant_config=W_INT8_PER_GROUP_CONFIG)
    elif args.quant_scheme == 'w_uint8_per_group_asym':
        quant_config = Config(global_quant_config=W_UINT8_PER_GROUP_CONFIG)
    elif args.quant_scheme == 'w_int8_per_channel_a_int8_per_tensor_sym':
        quant_config = Config(global_quant_config=W_INT8_PER_CHANNEL_A_INT8_PER_TENSOR_CONFIG)
    elif args.quant_scheme == 'w_int8_a_int8_per_tensor_sym':
        quant_config = Config(global_quant_config=W_INT8_A_INT8_PER_TENSOR_CONFIG)
    elif args.quant_scheme == 'w_uint8_a_uint8_per_tensor_asym':
        quant_config = Config(global_quant_config=W_UINT8_A_UINT8_PER_TENSOR_CONFIG)
    elif args.quant_scheme == 'w_int8_a_int8_per_tensor_sym_dynamic':
        quant_config = Config(global_quant_config=W_INT8_A_INT8_PER_TENSOR_DYNAMIC_CONFIG)
    elif args.quant_scheme == "w_mx_fp8":
        quant_config = Config(global_quant_config=W_MX_FP8_CONFIG)
    elif args.quant_scheme == "w_mx_fp8_a_mx_fp8":
        quant_config = Config(global_quant_config=W_MX_FP8_A_MX_FP8_CONFIG)
    elif args.quant_scheme == 'w_int8_a_int8_per_token_dynamic':  # only support batch_size=1 for activation per-token
        quant_config = Config(global_quant_config=W_INT8_A_INT8_PER_TOKEN_DYNAMIC_CONFIG)
    elif args.quant_scheme == 'w_bfp16':
        quant_config = Config(global_quant_config=W_BFP16_CONFIG)
    elif args.quant_scheme == 'w_bfp16_a_bfp16':
        quant_config = Config(global_quant_config=W_BFP16_A_BFP16_CONFIG)
    elif args.quant_scheme == 'w_mx6':
        quant_config = Config(global_quant_config=W_MX6_CONFIG)
    elif args.quant_scheme == 'w_mx6_a_mx6':
        quant_config = Config(global_quant_config=W_MX6_A_MX6_CONFIG)
# from rls
    elif args.quant_scheme == 'w_fp8_per_channel_sym':
        quant_config = Config(global_quant_config=W_FP8_A_FP8_O_FP8_PER_CHANNEL_SYM_CONFIG)
    elif args.quant_scheme == 'w_mx_fp6_e3m2_per_group_sym':
        quant_config = Config(global_quant_config=W_MX_FP6_E3M2_PER_GROUP_SYM_CONFIG)
    elif args.quant_scheme == 'w_mx_fp6_e2m3_per_group_sym':
        quant_config = Config(global_quant_config=W_MX_FP6_E2M3_PER_GROUP_SYM_CONFIG)
    elif args.quant_scheme == 'w_mx_fp4_per_group_sym':
        quant_config = Config(global_quant_config=W_MX_FP4_PER_GROUP_SYM_CONFIG)
    elif args.quant_scheme == 'w_mx_int8_per_group_sym':
        quant_config = Config(global_quant_config=W_MX_INT8_PER_GROUP_SYM_CONFIG)
    elif args.quant_scheme == 'w_bfp16_per_group_sym':
        quant_config = Config(global_quant_config=W_BFP16_PER_GROUP_SYM_CONFIG)
    elif args.quant_scheme == 'w_int4_per_channel_asym':
        quant_config = Config(global_quant_config=W_INT4_PER_CHANNEL_ASYM_CONFIG, )
    elif args.quant_scheme == 'w_int4_per_group_asym':
        quant_config = Config(global_quant_config=W_INT4_PER_GROUP_ASYM_CONFIG, )
        quant_config.global_quant_config.weight = replace(quant_config.global_quant_config.weight, group_size=args.group_size)
    elif args.quant_scheme == 'w_uint4_per_group_sym':
        quant_config = Config(global_quant_config=W_UINT4_PER_GROUP_SYM_CONFIG)
        quant_config.global_quant_config.weight = replace(quant_config.global_quant_config.weight, group_size=args.group_size)
    elif args.quant_scheme == 'w_uint4_per_channel_sym':
        quant_config = Config(global_quant_config=W_UINT4_PER_CHANNEL_SYM_CONFIG)
        quant_config.global_quant_config.weight = replace(quant_config.global_quant_config.weight, group_size=args.group_size)
    elif args.quant_scheme == 'w_uint4_per_channel_asym':
        quant_config = Config(global_quant_config=W_UINT4_PER_CHANNEL_ASYM_CONFIG)
        quant_config.global_quant_config.weight = replace(quant_config.global_quant_config.weight, group_size=args.group_size)
    elif args.quant_scheme == 'w_int8_per_tensor_percentile':
        quant_config = Config(global_quant_config=W_INT8_A_INT8_PER_TENSER_PERCENTILE_CONFIG)
    elif args.quant_scheme == 'w_int8_per_tensor_mse':
        quant_config = Config(global_quant_config=W_INT8_A_INT8_PER_TENSER_MSE_CONFIG)
    elif args.quant_scheme == 'w_uint8_per_tensor_percentile':
        quant_config = Config(global_quant_config=W_UINT8_A_UINT8_PER_TENSER_PERCENTILE_CONFIG)
    elif args.quant_scheme == 'w_uint8_per_tensor_mse':
        quant_config = Config(global_quant_config=W_UINT8_A_UINT8_PER_TENSER_MSE_CONFIG)
    elif args.quant_scheme == 'w_uint4_per_group_a_int8_per_tensor':
        quant_config = Config(global_quant_config=W_UINT4_PER_GROUP_A_INT8_PER_TENSOR_CONFIG)
    elif args.quant_scheme == 'w_uint4_per_channel_a_int8_per_tensor':
        quant_config = Config(global_quant_config=W_UINT4_PER_CHANNEL_A_INT8_PER_TENSOR_CONFIG)
    else:
        quant_config = Config(global_quant_config=FLOAT16_CONFIG)

    # Set up `Config` with `layer_quant_config`
    if args.kv_cache_dtype is not None:
        if args.kv_cache_dtype == "fp8":
            KV_CACHE_SPEC = FP8_PER_TENSOR_SPEC

        if model_type not in MODEL_NAME_KV_LAYERS_MAP.keys():
            raise ValueError(f"KV cache configuration of {model_type} could not be supported automaticly,"
                             "please add the KV layers in MODEL_NAME_KV_LAYERS_MAP")

        kv_layers_name = MODEL_NAME_KV_LAYERS_MAP[model_type]
        KV_CACHE_CFG: Dict[str, QuantizationConfig] = {}
        for layer_name in kv_layers_name:
            KV_CACHE_CFG[layer_name] = QuantizationConfig(input_tensors=quant_config.global_quant_config.input_tensors,
                                                          weight=quant_config.global_quant_config.weight,
                                                          output_tensors=KV_CACHE_SPEC)
        quant_config = replace(quant_config, layer_quant_config=KV_CACHE_CFG)

    # Set up `Config` with `exclude`
    if "c4ai-command-r-08-2024" in args.model_dir.lower():  # no quantization for particular layer
        MODEL_NAME_EXCLUDE_LAYERS_MAP["cohere"].append("*2.down_proj")

    if args.exclude_layers is None:
        if model_type in MODEL_NAME_EXCLUDE_LAYERS_MAP:
            EXCLUDE_LAYERS = MODEL_NAME_EXCLUDE_LAYERS_MAP[model_type]
        else:
            EXCLUDE_LAYERS = ["lm_head"]
            import warnings
            warnings.warn(
                f'Exclude layers configuration for {model_type} could not be supported automatically.'
                'Using EXCLUDE_LAYERS = ["lm_head"]. Please customize the exclude layers in MODEL_NAME_EXCLUDE_LAYERS_MAP.',
                UserWarning)
    else:
        EXCLUDE_LAYERS = args.exclude_layers

    quant_config = replace(quant_config, exclude=EXCLUDE_LAYERS)

    # Set up `Config` with `pre_quant_opt_config`
    if "rotation" in args.pre_quantization_optimization:
        from quark.torch.quantization.config.config import RotationConfig
        pre_quant_optimization = RotationConfig()
        pre_quant_config_file = 'models/' + model_type + '/rotation_config.json'
        with open(pre_quant_config_file, 'r') as file:
            pre_quant_config_info = json.load(file)
        pre_quant_optimization.scaling_layers = pre_quant_config_info['scaling_layers']
        quant_config.pre_quant_opt_config.append(pre_quant_optimization)
    if 'smoothquant' in args.pre_quantization_optimization:
        pre_quant_optimization = SmoothQuantConfig()
        # SmoothQuant and AWQ share the same algo_config_file
        if "llama-3-8" in args.model_dir.lower():  # LLaMA-3 has GQA (Group Query Attention)
            pre_quant_config_file = 'models/' + model_type + '/llama3_8b_awq_config.json'
        elif "qwen2-7b" in args.model_dir.lower():  # QWen2 has GQA
            pre_quant_config_file = 'models/' + model_type + '/qwen2_7b_awq_config.json'
        else:
            pre_quant_config_file = 'models/' + model_type + '/awq_config.json'
        with open(pre_quant_config_file, 'r') as file:
            pre_quant_config_info = json.load(file)
        assert pre_quant_optimization is not None and hasattr(pre_quant_optimization, 'scaling_layers')
        pre_quant_optimization.scaling_layers = pre_quant_config_info['scaling_layers']
        pre_quant_optimization.model_decoder_layers = pre_quant_config_info['model_decoder_layers']
        # For GQA models, num_attention_heads and num_key_value_heads must be set in config file,
        # otherwise o_project in GQA will not be smoothed (other linears are still smoothed).
        pre_quant_optimization.num_attention_heads = pre_quant_config_info.get(
            'num_attention_heads',
            -1)  # o_project in GQA will not be smoothed if num_attention_heads is not set in config file.
        pre_quant_optimization.num_key_value_heads = pre_quant_config_info.get(
            'num_key_value_heads',
            -1)  # o_project in GQA will not be smoothed if num_key_value_heads is not set in config file.
        pre_quant_optimization.alpha = pre_quant_config_info.get('alpha', 1.0)  # set smooth alpha: default value 1.0
        quant_config.pre_quant_opt_config.append(pre_quant_optimization)
    # Set up `Config` with `algo_config`
    if args.quant_algo == 'autosmoothquant':
        quant_config = replace(quant_config, algo_config=AutoSmoothQuantConfig())
        if "llama-3-8" in args.model_dir.lower():  # LLaMA-3 has GQA (Group Query Attention)
            algo_config_file = 'models/' + model_type + '/llama3_8b_awq_config.json'
        elif "Qwen2-7B" in args.model_dir:  # QWen2 has GQA (Group Query Attention)
            algo_config_file = 'models/' + model_type + '/qwen2_7b_awq_config.json'
        else:
            algo_config_file = 'models/' + model_type + '/awq_config.json'
        with open(algo_config_file, 'r') as file:
            algo_config_info = json.load(file)
        assert quant_config.algo_config is not None and hasattr(quant_config.algo_config, 'scaling_layers')
        quant_config.algo_config.scaling_layers = algo_config_info['scaling_layers']
        quant_config.algo_config.model_decoder_layers = algo_config_info['model_decoder_layers']
        # For GQA models, num_attention_heads and num_key_value_heads must be set in config file,
        # otherwise o_project in GQA will not be smoothed (other linears are still smoothed).
        # For GQA models, num_attention_heads and num_key_value_heads must be set in config file,
        # otherwise o_project in GQA will not be smoothed (other linears are still smoothed).
        quant_config.algo_config.num_attention_heads = algo_config_info.get(
            'num_attention_heads',
            -1)  # o_project in GQA will not be smoothed if num_attention_heads is not set in config file.
        quant_config.algo_config.num_key_value_heads = algo_config_info.get(
            'num_key_value_heads',
            -1)  # o_project in GQA will not be smoothed if num_key_value_heads is not set in config file.
    if args.quant_algo == 'awq':
        # AWQ is only tested with w_int4/uint4_per_group quantization in Quark
        assert args.quant_scheme in [
            'w_uint4_per_group_asym', "w_int4_per_group_sym", "w_int8_per_group_sym", "w_uint8_per_group_asym",
            "w_uint4_per_group_a_int8_per_tensor", "w_uint4_per_channel_asym", "w_uint4_per_channel_a_int8_per_tensor"
        ]
        quant_config = replace(quant_config, algo_config=AWQConfig())
        if "llama-3-8" in args.model_dir.lower():  # LLaMA-3 has GQA (Group Query Attention)
            algo_config_file = 'models/' + model_type + '/llama3_8b_awq_config.json'
        elif "Qwen2-7B" in args.model_dir:  # QWen2 has GQA (Group Query Attention)
            algo_config_file = 'models/' + model_type + '/qwen2_7b_awq_config.json'
        else:
            algo_config_file = 'models/' + model_type + '/awq_config.json'
        with open(algo_config_file, 'r') as file:
            algo_config_info = json.load(file)
        assert quant_config.algo_config is not None and hasattr(quant_config.algo_config, 'scaling_layers')
        quant_config.algo_config.scaling_layers = algo_config_info['scaling_layers']
        quant_config.algo_config.model_decoder_layers = algo_config_info['model_decoder_layers']
        # For GQA models, num_attention_heads and num_key_value_heads must be set in config file,
        # otherwise o_project in GQA will not be smoothed (other linears are still smoothed).
        quant_config.algo_config.num_attention_heads = algo_config_info.get(
            'num_attention_heads',
            -1)  # o_project in GQA will not be smoothed if num_attention_heads is not set in config file.
        quant_config.algo_config.num_key_value_heads = algo_config_info.get(
            'num_key_value_heads',
            -1)  # o_project in GQA will not be smoothed if num_key_value_heads is not set in config file.
    elif args.quant_algo == 'gptq':
        # GPTQ is only tested with uint4_per_group quantization in Quark
        assert args.quant_scheme in ['w_uint4_per_group_asym', "w_uint4_per_channel_asym"]
        quant_config = replace(quant_config, algo_config=GPTQConfig())
        algo_config_file = 'models/' + model_type + '/gptq_config.json'
        with open(algo_config_file, 'r') as file:
            algo_config_info = json.load(file)
        assert quant_config.algo_config is not None and hasattr(quant_config.algo_config, 'inside_layer_modules')
        quant_config.algo_config.inside_layer_modules = algo_config_info['inside_layer_modules']
        quant_config.algo_config.model_decoder_layers = algo_config_info['model_decoder_layers']

    if args.quant_algo is not None and model_type is None:
        raise ValueError(f"{args.quant_algo} is not tested for current model")

    return quant_config


MERGE_REALQ_CONFIG = JsonExporterConfig(weight_merge_groups=[["*up_proj", "*gate_proj"],
                                                             ["*q_proj", "*k_proj", "*v_proj"]],
                                        weight_format="real_quantized",
                                        pack_method="reorder")

NO_MERGE_REALQ_CONFIG = JsonExporterConfig(weight_format="real_quantized", pack_method="reorder")


def get_export_config(args: argparse.Namespace, model_type: str) -> ExporterConfig:
    export_config = None
    if args.no_weight_matrix_merge is False:
        export_config = ExporterConfig(json_export_config=MERGE_REALQ_CONFIG, onnx_export_config=OnnxExporterConfig())
    else:
        export_config = ExporterConfig(json_export_config=NO_MERGE_REALQ_CONFIG,
                                       onnx_export_config=OnnxExporterConfig())

    if args.kv_cache_dtype is not None:
        if model_type not in MODEL_NAME_KV_LAYERS_MAP.keys():
            raise ValueError(f"KV cache configuration of {model_type} could not be supported automaticly,"
                             "please add the KV layers in MODEL_NAME_KV_LAYERS_MAP")
        export_config.json_export_config.kv_cache_group = MODEL_NAME_KV_LAYERS_MAP[model_type]

    if args.pack_method == "order":
        export_config.json_export_config.pack_method = "order"

    return export_config
