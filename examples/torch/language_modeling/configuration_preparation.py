#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import json
import argparse
from dataclasses import replace
from typing import Dict

from quark.torch.quantization.config.config import Config, QuantizationSpec, QuantizationConfig, AWQConfig, AutoSmoothQuantConfig, SmoothQuantConfig, GPTQConfig
from quark.torch.quantization.config.type import Dtype, QSchemeType, ScaleType, RoundType
from quark.torch.quantization.observer.observer import PlaceholderObserver, PerTensorMinMaxObserver, PerChannelMinMaxObserver, PerGroupMinMaxObserver, PerBlockMXObserver, PerBlockBFPObserver
from quark.torch.export.config.config import ExporterConfig, JsonExporterConfig, OnnxExporterConfig
'''
Instructions for Setting Up Quark Quantization Configuration:
Step 1: Configure `QuantizationSpec` for torch.Tensors. Specify attributes such as dtype, observer_cls, etc.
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

# Step 1: Configure `QuantizationSpec` for torch.Tensors. Specify attributes such as dtype, observer_cls, etc.

FLOAT16_SPEC = QuantizationSpec(dtype=Dtype.float16, observer_cls=PlaceholderObserver)

BFLOAT16_SPEC = QuantizationSpec(dtype=Dtype.bfloat16, observer_cls=PlaceholderObserver)

FP8_PER_TENSOR_SPEC = QuantizationSpec(dtype=Dtype.fp8_e4m3,
                                       qscheme=QSchemeType.per_tensor,
                                       observer_cls=PerTensorMinMaxObserver,
                                       is_dynamic=False)

INT4_PER_TENSER_SPEC = QuantizationSpec(dtype=Dtype.int4,
                                        qscheme=QSchemeType.per_tensor,
                                        observer_cls=PerTensorMinMaxObserver,
                                        symmetric=True,
                                        scale_type=ScaleType.float,
                                        round_method=RoundType.half_even,
                                        is_dynamic=False)

INT4_PER_CHANNEL_SPEC = QuantizationSpec(dtype=Dtype.int4,
                                         observer_cls=PerChannelMinMaxObserver,
                                         symmetric=True,
                                         scale_type=ScaleType.float,
                                         round_method=RoundType.half_even,
                                         qscheme=QSchemeType.per_channel,
                                         ch_axis=0,
                                         is_dynamic=False)

INT8_PER_CHANNEL_SPEC = QuantizationSpec(dtype=Dtype.int8,
                                         observer_cls=PerChannelMinMaxObserver,
                                         symmetric=True,
                                         scale_type=ScaleType.float,
                                         round_method=RoundType.half_even,
                                         qscheme=QSchemeType.per_channel,
                                         ch_axis=0,
                                         is_dynamic=False)

INT4_PER_GROUP_SYM_SPEC = QuantizationSpec(dtype=Dtype.int4,
                                           observer_cls=PerGroupMinMaxObserver,
                                           symmetric=True,
                                           scale_type=ScaleType.float,
                                           round_method=RoundType.half_even,
                                           qscheme=QSchemeType.per_group,
                                           ch_axis=1,
                                           is_dynamic=False,
                                           group_size=128)

UINT4_PER_GROUP_ASYM_SPEC = QuantizationSpec(dtype=Dtype.uint4,
                                             observer_cls=PerGroupMinMaxObserver,
                                             symmetric=False,
                                             scale_type=ScaleType.float,
                                             round_method=RoundType.half_even,
                                             qscheme=QSchemeType.per_group,
                                             ch_axis=1,
                                             is_dynamic=False,
                                             group_size=128)

INT8_PER_TENSER_SPEC = QuantizationSpec(dtype=Dtype.int8,
                                        qscheme=QSchemeType.per_tensor,
                                        observer_cls=PerTensorMinMaxObserver,
                                        symmetric=True,
                                        scale_type=ScaleType.float,
                                        round_method=RoundType.half_even,
                                        is_dynamic=False)

UINT8_PER_TENSER_ASPEC = QuantizationSpec(dtype=Dtype.uint8,
                                          qscheme=QSchemeType.per_tensor,
                                          observer_cls=PerTensorMinMaxObserver,
                                          symmetric=False,
                                          scale_type=ScaleType.float,
                                          round_method=RoundType.half_even,
                                          is_dynamic=False)

INT8_PER_TOKEN_DYNAMIC_SPEC = QuantizationSpec(dtype=Dtype.int8,
                                               observer_cls=PerChannelMinMaxObserver,
                                               symmetric=True,
                                               scale_type=ScaleType.float,
                                               round_method=RoundType.half_even,
                                               qscheme=QSchemeType.per_channel,
                                               ch_axis=1,
                                               is_dynamic=True)

INT8_PER_TENSER_DYNAMIC_SPEC = QuantizationSpec(dtype=Dtype.int8,
                                                qscheme=QSchemeType.per_tensor,
                                                observer_cls=PerTensorMinMaxObserver,
                                                symmetric=True,
                                                scale_type=ScaleType.float,
                                                round_method=RoundType.half_even,
                                                is_dynamic=True)

INT8_PER_GROUP_SYM_SPEC = QuantizationSpec(dtype=Dtype.int8,
                                           observer_cls=PerGroupMinMaxObserver,
                                           symmetric=True,
                                           scale_type=ScaleType.float,
                                           round_method=RoundType.half_even,
                                           qscheme=QSchemeType.per_group,
                                           ch_axis=1,
                                           is_dynamic=False,
                                           group_size=128)

UINT8_PER_GROUP_ASYM_SPEC = QuantizationSpec(dtype=Dtype.uint8,
                                             observer_cls=PerGroupMinMaxObserver,
                                             symmetric=False,
                                             scale_type=ScaleType.float,
                                             round_method=RoundType.half_even,
                                             qscheme=QSchemeType.per_group,
                                             ch_axis=1,
                                             is_dynamic=False,
                                             group_size=128)

W_MX_FP8_SPEC = QuantizationSpec(dtype=Dtype.mx,
                                 observer_cls=PerBlockMXObserver,
                                 qscheme=QSchemeType.per_group,
                                 mx_element_dtype=Dtype.fp8_e4m3,
                                 ch_axis=-1,
                                 group_size=32,
                                 is_dynamic=False,
                                 round_method=RoundType.half_even)
A_MX_FP8_SPEC = QuantizationSpec(dtype=Dtype.mx,
                                 observer_cls=PerBlockMXObserver,
                                 qscheme=QSchemeType.per_group,
                                 mx_element_dtype=Dtype.fp8_e4m3,
                                 ch_axis=-1,
                                 group_size=32,
                                 is_dynamic=True,
                                 round_method=RoundType.half_even)

W_BFP16_SPEC = QuantizationSpec(dtype=Dtype.int8,
                                symmetric=True,
                                observer_cls=PerBlockBFPObserver,
                                qscheme=QSchemeType.per_group,
                                is_dynamic=False,
                                ch_axis=-1,
                                scale_type=ScaleType.float,
                                group_size=8,
                                round_method=RoundType.half_even)
A_BFP16_SPEC = QuantizationSpec(dtype=Dtype.int8,
                                symmetric=True,
                                observer_cls=PerBlockBFPObserver,
                                qscheme=QSchemeType.per_group,
                                is_dynamic=True,
                                ch_axis=-1,
                                scale_type=ScaleType.float,
                                group_size=8,
                                round_method=RoundType.half_even)

W_MX6_SPEC = QuantizationSpec(
    dtype=Dtype.mx6,
    observer_cls=PerBlockMXObserver,
    qscheme=QSchemeType.per_group,
    ch_axis=-1,
    group_size=32,
    is_dynamic=False,
    round_method=RoundType.half_even)
A_MX6_SPEC = QuantizationSpec(
    dtype=Dtype.mx6,
    observer_cls=PerBlockMXObserver,
    qscheme=QSchemeType.per_group,
    ch_axis=-1,
    group_size=32,
    is_dynamic=True,
    round_method=RoundType.half_even)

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

# Step 3: Set up the overall `Config` for the model.

MODEL_NAME_KV_LAYERS_MAP = {
    "llama": ["*k_proj", "*v_proj"],
    "opt": ["*k_proj", "*v_proj"],
    "qwen2moe": ["*k_proj", "*v_proj"],
    "qwen2": ["*k_proj", "*v_proj"],
    "qwen": ["*c_attn"],
    "chatglm": ["*query_key_value"],
    "phi3": ["*qkv_proj"],
    "phi": ["*k_proj", "*v_proj"],
    "mistral": ["*k_proj", "*v_proj"],
    "mixtral": ["*k_proj", "*v_proj"],
    "gptj": ["*k_proj", "*v_proj"],
    "grok": ["*k_proj", "*v_proj"],
    "cohere": ["*k_proj", "*v_proj"],
    "dbrx": ["*Wqkv"],
    "deepseek": ["*k_proj", "*v_proj"]
}

MODEL_NAME_EXCLUDE_LAYERS_MAP = {
        "llama": ["lm_head"],
        "opt": ["lm_head"],
        "qwen2moe": ["lm_head", "*.gate", "*.shared_expert_gate"],
        "qwen2": ["lm_head"],
        "qwen": ["lm_head"],
        "chatglm": ["transformer.output_layer"],
        "phi3": ["lm_head"],
        "phi": ["lm_head"],
        "mistral": ["lm_head"],
        "mixtral": ["lm_head", "*.gate"],
        "gptj": ["lm_head"],
        "grok": ["lm_head", "*.gate"],
        "cohere": ["lm_head"],
        "dbrx": ["lm_head", "*router.layer"],
        "deepseek": ["lm_head", "*.gate"]}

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

    if model_type in MODEL_NAME_EXCLUDE_LAYERS_MAP:
        EXCLUDE_LAYERS = MODEL_NAME_EXCLUDE_LAYERS_MAP[model_type]
    else:
        EXCLUDE_LAYERS = ["lm_head"]
        import warnings
        warnings.warn(
            f'Exclude layers configuration for {model_type} could not be supported automatically.'
            'Using EXCLUDE_LAYERS = ["lm_head"]. Please customize the exclude layers in MODEL_NAME_EXCLUDE_LAYERS_MAP.',
            UserWarning)

    quant_config = replace(quant_config, exclude=EXCLUDE_LAYERS)

    # Set up `Config` with `pre_quant_opt_config`
    if "rotation" in args.pre_quantization_optimization:
        from quark.torch.quantization.config.config import RotationConfig
        pre_quant_optimization = RotationConfig()
        pre_quant_config_file = 'models/' + model_type + '/rotation_config.json'
        with open(pre_quant_config_file, 'r') as file:
            pre_quant_config_info = json.load(file)
        pre_quant_optimization.pre_quant_config_info = pre_quant_config_info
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
            'w_uint4_per_group_asym', "w_int4_per_group_sym", "w_int8_per_group_sym", "w_uint8_per_group_asym"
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
        assert args.quant_scheme in ['w_uint4_per_group_asym']
        quant_config = replace(quant_config, algo_config=GPTQConfig())
        algo_config_file = 'models/' + model_type + '/gptq_config.json'
        with open(algo_config_file, 'r') as file:
            algo_config_info = json.load(file)
        assert quant_config.algo_config is not None and hasattr(quant_config.algo_config, 'inside_layer_modules')
        quant_config.algo_config.inside_layer_modules = algo_config_info['inside_layer_modules']
        quant_config.algo_config.model_decoder_layers = algo_config_info['model_decoder_layers']

    if args.pack_method is not None:
        quant_config = replace(quant_config, pack_method=args.pack_method)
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
