#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import os
import sys
import pytest
import torch
from torch.utils.data import DataLoader
from dataclasses import replace
from transformers import AutoModelForCausalLM, AutoTokenizer

from quark.torch import ModelQuantizer
from quark.torch.quantization.config.config import Config, QuantizationSpec, QuantizationConfig, AWQConfig, SmoothQuantConfig, RotationConfig, AutoSmoothQuantConfig
from quark.torch.quantization.config.type import Dtype, QSchemeType, ScaleType, RoundType
from quark.torch.quantization.observer.observer import PlaceholderObserver, PerTensorMinMaxObserver, PerChannelMinMaxObserver, PerGroupMinMaxObserver, PerTensorPercentileObserver, PerTensorMSEObserver
from quark.torch.export.config.config import ExporterConfig, JsonExporterConfig, OnnxExporterConfig
from quark.shares.utils.testing_utils import torch_device

# Quant_Spec
FLOAT16_SPEC = QuantizationSpec(dtype=Dtype.float16, observer_cls=PlaceholderObserver)

BFLOAT16_SPEC = QuantizationSpec(dtype=Dtype.bfloat16, observer_cls=PlaceholderObserver)

FP8_PER_TENSOR_SPEC = QuantizationSpec(dtype=Dtype.fp8_e4m3,
                                       qscheme=QSchemeType.per_tensor,
                                       observer_cls=PerTensorMinMaxObserver,
                                       is_dynamic=False)

FP8_E5M2_PER_TENSOR_SPEC = QuantizationSpec(dtype=Dtype.fp8_e5m2,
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

INT4_PER_GROUP_SYM_SPEC = QuantizationSpec(dtype=Dtype.int4,
                                           observer_cls=PerGroupMinMaxObserver,
                                           symmetric=True,
                                           scale_type=ScaleType.float,
                                           round_method=RoundType.half_even,
                                           qscheme=QSchemeType.per_group,
                                           ch_axis=1,
                                           is_dynamic=False,
                                           group_size=128)

DEFAULT_UINT4_PER_GROUP_ASYM_SPEC = QuantizationSpec(dtype=Dtype.uint4,
                                                     observer_cls=PerGroupMinMaxObserver,
                                                     symmetric=False,
                                                     scale_type=ScaleType.float,
                                                     round_method=RoundType.half_even,
                                                     qscheme=QSchemeType.per_group,
                                                     ch_axis=1,
                                                     is_dynamic=False,
                                                     group_size=128)

DEFAULT_UINT8_PER_GROUP_ASYM_SPEC = QuantizationSpec(dtype=Dtype.uint8,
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

INT8_PER_TENSER_DYNAMIC_SPEC = QuantizationSpec(dtype=Dtype.int8,
                                                qscheme=QSchemeType.per_tensor,
                                                observer_cls=PerTensorMinMaxObserver,
                                                symmetric=True,
                                                scale_type=ScaleType.float,
                                                round_method=RoundType.half_even,
                                                is_dynamic=True)

# Float16 config
DEFAULT_FLOAT16_CONFIG = QuantizationConfig(input_tensors=FLOAT16_SPEC, weight=FLOAT16_SPEC)

# Fp8(e4m3) config
DEFAULT_W_FP8_A_FP8_PER_TENSOR_CONFIG = QuantizationConfig(input_tensors=FP8_PER_TENSOR_SPEC,
                                                           weight=FP8_PER_TENSOR_SPEC)

DEFAULT_W_FP8_A_FP8_OFP8_PER_TENSOR_CONFIG = QuantizationConfig(input_tensors=FP8_PER_TENSOR_SPEC,
                                                                weight=FP8_PER_TENSOR_SPEC,
                                                                output_tensors=FP8_PER_TENSOR_SPEC)

# Fp8(e5m2) config
DEFAULT_W_FP8E5M2_A_FP8E5M2_PER_TENSOR_CONFIG = QuantizationConfig(input_tensors=FP8_E5M2_PER_TENSOR_SPEC,
                                                                   weight=FP8_E5M2_PER_TENSOR_SPEC)

DEFAULT_W_FP8E5M2_A_FP8E5M2_OFP8E5M2_PER_TENSOR_CONFIG = QuantizationConfig(input_tensors=FP8_E5M2_PER_TENSOR_SPEC,
                                                                            weight=FP8_E5M2_PER_TENSOR_SPEC,
                                                                            output_tensors=FP8_E5M2_PER_TENSOR_SPEC)

# Per tensor config
DEFAULT_W_INT4_PER_TENSOR_CONFIG = QuantizationConfig(weight=INT4_PER_TENSER_SPEC)

DEFAULT_W_INT4_BIAS_INT4_PER_TENSOR_CONFIG = QuantizationConfig(weight=INT4_PER_TENSER_SPEC, bias=INT4_PER_TENSER_SPEC)

DEFAULT_W_INT8_A_INT8_PER_TENSOR_CONFIG = QuantizationConfig(input_tensors=INT8_PER_TENSER_SPEC,
                                                             weight=INT8_PER_TENSER_SPEC)

DEFAULT_W_INT8_A_INT8_PER_TENSOR_DYNAMIC_CONFIG = QuantizationConfig(input_tensors=INT8_PER_TENSER_DYNAMIC_SPEC,
                                                                     weight=INT8_PER_TENSER_DYNAMIC_SPEC)

# Per Channel Config
DEFAULT_W_INT4_PER_CHANNEL_CONFIG = QuantizationConfig(weight=INT4_PER_CHANNEL_SPEC)

# Per Group Config
DEFAULT_W_INT4_PER_GROUP_SYM_CONFIG = QuantizationConfig(weight=INT4_PER_GROUP_SYM_SPEC)

DEFAULT_W_UINT4_PER_GROUP_CONFIG = QuantizationConfig(weight=DEFAULT_UINT4_PER_GROUP_ASYM_SPEC)

DEFAULT_W_UINT8_PER_GROUP_CONFIG = QuantizationConfig(weight=DEFAULT_UINT8_PER_GROUP_ASYM_SPEC)

DEFAULT_W_UINT4_A_BFLOAT16_PER_GROUP_CONFIG = QuantizationConfig(input_tensors=BFLOAT16_SPEC,
                                                                 weight=DEFAULT_UINT4_PER_GROUP_ASYM_SPEC)

DEFAULT_W_UINT8_A_BFLOAT16_PER_GROUP_CONFIG = QuantizationConfig(input_tensors=BFLOAT16_SPEC,
                                                                 weight=DEFAULT_UINT8_PER_GROUP_ASYM_SPEC)

# Default AWQ Config
DEFAULT_AWQ_CONFIG = Config(global_quant_config=DEFAULT_W_UINT4_PER_GROUP_CONFIG, algo_config=AWQConfig())

# Default SmoothQuant Config
DEFAULT_SMOOTH_QUANT_CONFIG = Config(global_quant_config=DEFAULT_W_UINT4_PER_GROUP_CONFIG,
                                     pre_quant_opt_config=SmoothQuantConfig())

# Default AutoSmoothQuant Config
DEFAULT_AutoSmoothQuant_CONFIG = Config(global_quant_config=DEFAULT_W_UINT4_PER_GROUP_CONFIG,
                                        algo_config=AutoSmoothQuantConfig())

# Exporting Config
MERGE_REALQ_CONFIG = JsonExporterConfig(weight_merge_groups=[["*up_proj", "*gate_proj"],
                                                             ["*q_proj", "*k_proj", "*v_proj"]],
                                        weight_format="real_quantized",
                                        pack_method="reorder")

DEFAULT_EXPORTER_CONFIG = ExporterConfig(json_export_config=MERGE_REALQ_CONFIG, onnx_export_config=OnnxExporterConfig())

# mutil_gpu should disable lm_head replacement in opt, qwen, llama, and it is needed in algos.
EXCLUDE_LAYERS = ["lm_head"]

sys.path.append("..")


def get_dataloader(model_name="facebook/opt-125m", device=torch_device):
    text = "Hello, how are you?"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenized_outputs = tokenizer(text, return_tensors="pt")
    calib_dataloader = DataLoader(tokenized_outputs['input_ids'].to(device))
    return calib_dataloader


def quantize_model(quant_config, model_name="facebook/opt-125m", multi_gpu=False):

    # Get quantizer
    quantizer = ModelQuantizer(quant_config)

    if multi_gpu:
        model = AutoModelForCausalLM.from_pretrained(model_name,
                                                     device_map="auto",
                                                     torch_dtype="auto",
                                                     trust_remote_code=True)
        model.eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name)
        model.eval()
        model = model.to(torch_device)
    # Get dataloader, if multi_gpu, give the first layer's device
    calib_dataloader = get_dataloader(model_name, model.device)

    quant_model = quantizer.quantize_model(model, calib_dataloader)
    # Inference with quantized model
    for i in calib_dataloader:
        quant_model(i)

    return quant_model


@pytest.mark.parametrize("quant_config", [
    (DEFAULT_FLOAT16_CONFIG),
    (DEFAULT_W_INT4_PER_GROUP_SYM_CONFIG),
    (DEFAULT_W_FP8_A_FP8_PER_TENSOR_CONFIG),
    (DEFAULT_W_FP8_A_FP8_OFP8_PER_TENSOR_CONFIG),
    (DEFAULT_W_FP8E5M2_A_FP8E5M2_PER_TENSOR_CONFIG),
    (DEFAULT_W_FP8E5M2_A_FP8E5M2_OFP8E5M2_PER_TENSOR_CONFIG),
    (DEFAULT_W_INT4_PER_TENSOR_CONFIG),
    (DEFAULT_W_INT4_BIAS_INT4_PER_TENSOR_CONFIG),
    (DEFAULT_W_INT4_PER_CHANNEL_CONFIG),
    (DEFAULT_W_UINT4_PER_GROUP_CONFIG),
    (DEFAULT_W_UINT4_A_BFLOAT16_PER_GROUP_CONFIG),
    (DEFAULT_W_INT8_A_INT8_PER_TENSOR_CONFIG),
    (DEFAULT_W_INT8_A_INT8_PER_TENSOR_DYNAMIC_CONFIG),
    (DEFAULT_W_UINT8_PER_GROUP_CONFIG),
    (DEFAULT_W_UINT8_A_BFLOAT16_PER_GROUP_CONFIG),
])
def test_smoke_basic_quantization(quant_config):
    '''
    Test Features:
        Data Type:                Float16 / Bfloat16 / Int4 / Uint4 / Int8 / FP8(e4m3fn) / FP8(e5m2)
        Quantization Strategies:  Post Training Weight-Only Quantization / Post Training Dynamic Quantization / Post Training Static Quantization
        Quantization Scheme:      Per tensor / Per channel / Per group
        Symmetric:                Symmetric / Asymmetric
        In-Place Replace OP:      nn.Linear
    '''
    quant_config = Config(global_quant_config=quant_config, exclude=EXCLUDE_LAYERS)
    quantize_model(quant_config)
    # quantize_model(quant_config, multi_gpu=True)# TODO: uncomment after ROCM support multi-GPU


@pytest.mark.parametrize("global_config,kv_config", [
    (DEFAULT_W_FP8_A_FP8_PER_TENSOR_CONFIG, FP8_PER_TENSOR_SPEC),
    (DEFAULT_W_FP8E5M2_A_FP8E5M2_PER_TENSOR_CONFIG, FP8_E5M2_PER_TENSOR_SPEC),
])
def test_smoke_kv_cache_quant(global_config, kv_config):
    '''
    Test Features:
        KV-Cache Quant:           FP8 KV-Cache Quant
    '''
    quant_config = Config(global_quant_config=global_config)
    KV_CACHE_CFG = {
        "*v_proj": QuantizationConfig(input_tensors=kv_config, output_tensors=kv_config, weight=kv_config),
        "*k_proj": QuantizationConfig(input_tensors=kv_config, output_tensors=kv_config, weight=kv_config),
    }
    quant_config = replace(quant_config, layer_quant_config=KV_CACHE_CFG, exclude=EXCLUDE_LAYERS)

    quantize_model(quant_config)
    # quantize_model(quant_config, multi_gpu=True)# TODO: uncomment after ROCM support multi-GPU


@pytest.mark.parametrize("global_config,observer_cls", [
    (DEFAULT_W_INT4_PER_TENSOR_CONFIG, PerTensorPercentileObserver),
    (DEFAULT_W_FP8_A_FP8_PER_TENSOR_CONFIG, PerTensorPercentileObserver),
    (DEFAULT_W_FP8E5M2_A_FP8E5M2_PER_TENSOR_CONFIG, PerTensorPercentileObserver),
    (DEFAULT_W_INT4_PER_TENSOR_CONFIG, PerTensorMSEObserver),
    (DEFAULT_W_FP8_A_FP8_PER_TENSOR_CONFIG, PerTensorMSEObserver),
    (DEFAULT_W_FP8E5M2_A_FP8E5M2_PER_TENSOR_CONFIG, PerTensorMSEObserver),
])
def test_smoke_calibration_method(global_config, observer_cls):
    '''
    Test Features:
        Calibration method:       MinMax / Percentile / MSE
    '''
    quant_config = Config(global_quant_config=global_config, exclude=EXCLUDE_LAYERS)
    quant_config.global_quant_config.weight = replace(quant_config.global_quant_config.weight,
                                                      observer_cls=observer_cls)
    quantize_model(quant_config)
    # quantize_model(quant_config, multi_gpu=True)# TODO: uncomment after ROCM support multi-GPU


@pytest.mark.parametrize("global_config", [
    (DEFAULT_W_FP8_A_FP8_OFP8_PER_TENSOR_CONFIG),
    (DEFAULT_W_FP8E5M2_A_FP8E5M2_OFP8E5M2_PER_TENSOR_CONFIG),
])
def test_smoke_export_quark_fp8_safetensors(global_config):
    '''
    Test Features:
        Export Format:            Quark FP8 SafeTensors
    '''
    quant_config = Config(global_quant_config=global_config, exclude=EXCLUDE_LAYERS)

    with torch.inference_mode():
        export_path = "./smoke_test_output"
        from quark.torch import ModelExporter
        exporter = ModelExporter(config=DEFAULT_EXPORTER_CONFIG, export_dir=export_path)
        #        for multi_gpu in [False, True]:# TODO: uncomment after ROCM support multi-GPU
        for multi_gpu in [False]:
            model = quantize_model(quant_config, model_name="Qwen/Qwen1.5-0.5B", multi_gpu=multi_gpu)
            exporter.export_model_info(model, quant_config=quant_config)
        if os.path.isdir(export_path):
            try:
                os.rmdir(export_path)
            except OSError as e:
                pass


def test_smoke_export_quark_pergroup_safetensors():
    '''
    Test Features:
        Export Format:            Quark Per_group SafeTensors
    '''
    quant_config = Config(global_quant_config=DEFAULT_W_INT4_PER_GROUP_SYM_CONFIG, exclude=EXCLUDE_LAYERS)

    with torch.inference_mode():
        export_path = "./smoke_test_output"
        from quark.torch import ModelExporter
        exporter = ModelExporter(config=DEFAULT_EXPORTER_CONFIG, export_dir=export_path)
        #        for multi_gpu in [False, True]:# TODO: uncomment after ROCM support multi-GPU
        for multi_gpu in [False]:
            model = quantize_model(quant_config, model_name="Qwen/Qwen1.5-0.5B", multi_gpu=multi_gpu)
            exporter.export_model_info(model, quant_config=quant_config)
        if os.path.isdir(export_path):
            try:
                os.rmdir(export_path)
            except OSError as e:
                pass


def test_smoke_export_quark_pertensor_safetensors():
    '''
    Test Features:
        Export Format:            Quark Per_tensor SafeTensors
    '''
    quant_config = Config(global_quant_config=DEFAULT_W_INT8_A_INT8_PER_TENSOR_CONFIG, exclude=EXCLUDE_LAYERS)

    with torch.inference_mode():
        export_path = "./smoke_test_output"
        from quark.torch import ModelExporter
        exporter = ModelExporter(config=DEFAULT_EXPORTER_CONFIG, export_dir=export_path)
        #        for multi_gpu in [False, True]:# TODO: uncomment after ROCM support multi-GPU
        for multi_gpu in [False]:
            model = quantize_model(quant_config, model_name="Qwen/Qwen1.5-0.5B", multi_gpu=multi_gpu)
            exporter.export_model_info(model, quant_config=quant_config)
        if os.path.isdir(export_path):
            try:
                os.rmdir(export_path)
            except OSError as e:
                pass


def test_smoke_export_quark_perchannel_safetensors():
    '''
    Test Features:
        Export Format:            Quark Per_channel SafeTensors
    '''
    quant_config = Config(global_quant_config=DEFAULT_W_INT4_PER_CHANNEL_CONFIG, exclude=EXCLUDE_LAYERS)

    with torch.inference_mode():
        export_path = "./smoke_test_output"
        from quark.torch import ModelExporter
        exporter = ModelExporter(config=DEFAULT_EXPORTER_CONFIG, export_dir=export_path)
        #        for multi_gpu in [False, True]:# TODO: uncomment after ROCM support multi-GPU
        for multi_gpu in [False]:
            model = quantize_model(quant_config, model_name="Qwen/Qwen1.5-0.5B", multi_gpu=multi_gpu)
            exporter.export_model_info(model, quant_config=quant_config)
        if os.path.isdir(export_path):
            try:
                os.rmdir(export_path)
            except OSError as e:
                pass


@pytest.mark.parametrize("global_config,kv_config", [
    (DEFAULT_W_FP8_A_FP8_PER_TENSOR_CONFIG, FP8_PER_TENSOR_SPEC),
    (DEFAULT_W_FP8E5M2_A_FP8E5M2_PER_TENSOR_CONFIG, FP8_E5M2_PER_TENSOR_SPEC),
])
def test_smoke_export_vllm_adopt_safetensors(global_config, kv_config):
    '''
    Test Features:
        Export Format:            SafeTensors
    '''

    quant_config = Config(global_quant_config=global_config)
    KV_CACHE_CFG = {
        "*v_proj": QuantizationConfig(input_tensors=kv_config, output_tensors=kv_config, weight=kv_config),
        "*k_proj": QuantizationConfig(input_tensors=kv_config, output_tensors=kv_config, weight=kv_config),
    }
    quant_config = replace(quant_config, layer_quant_config=KV_CACHE_CFG, exclude=EXCLUDE_LAYERS)

    with torch.inference_mode():
        export_path = "./smoke_test_output"
        from quark.torch import ModelExporter
        exporter = ModelExporter(config=DEFAULT_EXPORTER_CONFIG, export_dir=export_path)
        #        for multi_gpu in [False, True]:# TODO: uncomment after ROCM support multi-GPU
        for multi_gpu in [False]:
            model = quantize_model(quant_config, model_name="Qwen/Qwen1.5-0.5B", multi_gpu=multi_gpu)
            exporter.export_model_info(model, "llama", torch.bfloat16, export_type="vllm-adopt")
        if os.path.isdir(export_path):
            try:
                os.rmdir(export_path)
            except OSError as e:
                pass


@pytest.mark.parametrize("global_config", [
    (DEFAULT_W_INT4_PER_TENSOR_CONFIG),
    (DEFAULT_W_FP8_A_FP8_PER_TENSOR_CONFIG),
    (DEFAULT_W_FP8E5M2_A_FP8E5M2_PER_TENSOR_CONFIG),
])
def test_smoke_export_onnx(global_config):
    '''
    Test Features:
        Export Format:            ONNX
    '''
    quant_config = Config(global_quant_config=global_config, exclude=EXCLUDE_LAYERS)
    with torch.inference_mode():
        calib_dataloader = get_dataloader()
        batch_iter = iter(calib_dataloader)
        input_args = next(batch_iter)

        from quark.torch import ModelExporter
        export_path = "./smoke_test_output"
        exporter = ModelExporter(config=DEFAULT_EXPORTER_CONFIG, export_dir=export_path)
        # for multi_gpu in [False, True]:# TODO: uncomment after ROCM support multi-GPU
        for multi_gpu in [False]:
            model = quantize_model(quant_config, multi_gpu=multi_gpu)
            exporter.export_onnx_model(model, input_args.to(model.device))
        if os.path.isdir(export_path):
            try:
                os.rmdir(export_path)
            except OSError as e:
                pass


def test_smoke_eager_save_load():
    '''
    Test Features:
        Eager mode save and load functions
    '''
    quant_config = Config(global_quant_config=DEFAULT_W_INT4_PER_GROUP_SYM_CONFIG, exclude=EXCLUDE_LAYERS)

    with torch.inference_mode():
        calib_dataloader = get_dataloader()
        batch_iter = iter(calib_dataloader)
        input_args = next(batch_iter)

        export_path = "./smoke_test_output"
        #        for multi_gpu in [False, True]:# TODO: uncomment after ROCM support multi-GPU
        for multi_gpu in [False]:
            quant_model = quantize_model(quant_config, model_name="facebook/opt-125m", multi_gpu=multi_gpu)
            saved_out = quant_model(input_args)
            from quark.torch import save_params
            save_params(quant_model, model_type="opt", export_dir=export_path)

            from quark.torch import load_params
            model = AutoModelForCausalLM.from_pretrained("facebook/opt-125m")
            model.eval()
            model = model.to(torch_device)
            json_path = export_path + "/opt.json"
            safetensors_path = export_path + "/opt.safetensors"
            loaded_model = load_params(model, json_path=json_path, safetensors_path=safetensors_path)
            loaded_out = loaded_model(input_args)

            assert torch.allclose(saved_out['logits'], loaded_out['logits'], atol=1e-2)

        if os.path.isdir(export_path):
            try:
                os.rmdir(export_path)
            except OSError as e:
                pass


def set_config_for_awq_or_smooth(algo_config):
    algo_config.scaling_layers = [{
        "prev_op": "self_attn_layer_norm",
        "layers": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
        "inp": "self_attn.q_proj",
        "module2inspect": "self_attn",
    }, {
        "prev_op": "self_attn.v_proj",
        "layers": ["self_attn.out_proj"],
        "inp": "self_attn.out_proj",
    }, {
        "prev_op": "final_layer_norm",
        "layers": ["fc1"],
        "inp": "fc1",
    }, {
        "prev_op": "fc1",
        "layers": ["fc2"],
        "inp": "fc2",
    }]
    algo_config.model_decoder_layers = "model.decoder.layers"
    return algo_config


def test_smoke_smooth_quant_quantization():
    '''
    Test Features:
        Pre-Quant Optimization:   SmoothQuant
    '''
    quant_config = DEFAULT_SMOOTH_QUANT_CONFIG
    quant_config.pre_quant_opt_config = set_config_for_awq_or_smooth(quant_config.pre_quant_opt_config)
    quant_config = replace(quant_config, exclude=EXCLUDE_LAYERS)
    quantize_model(quant_config)
    # quantize_model(quant_config, multi_gpu=True)# TODO: uncomment after ROCM support multi-GPU


def test_smoke_awq_quantization():
    '''
    Test Features:
        Quant Algorithm:          AWQ
    '''
    quant_config = DEFAULT_AWQ_CONFIG
    quant_config.algo_config = set_config_for_awq_or_smooth(quant_config.algo_config)
    quant_config = replace(quant_config, exclude=EXCLUDE_LAYERS)
    quantize_model(quant_config)
    # quantize_model(quant_config, multi_gpu=True)# TODO: uncomment after ROCM support multi-GPU


def test_smoke_autosmoothquant_quantization():
    '''
    Test Features:
        Quant Algorithm:          AWQ
    '''
    quant_config = DEFAULT_AutoSmoothQuant_CONFIG
    quant_config.algo_config = set_config_for_awq_or_smooth(quant_config.algo_config)
    quant_config = replace(quant_config, exclude=EXCLUDE_LAYERS)
    quantize_model(quant_config)
    # quantize_model(quant_config, multi_gpu=True)# TODO: uncomment after ROCM support multi-GPU


def test_smoke_smooth_quant_and_awq_quantization():
    '''
    Test Features:
        Pre-Quant Optimization:   SmoothQuant
        Quant Algorithm:          AWQ
    '''
    quant_config = Config(global_quant_config=DEFAULT_W_UINT4_PER_GROUP_CONFIG,
                          pre_quant_opt_config=SmoothQuantConfig(),
                          algo_config=AWQConfig(),
                          exclude=EXCLUDE_LAYERS)
    quant_config.pre_quant_opt_config = set_config_for_awq_or_smooth(quant_config.pre_quant_opt_config)
    quant_config.algo_config = set_config_for_awq_or_smooth(quant_config.algo_config)
    quantize_model(quant_config)


def test_smoke_rotation():
    '''
    Test Features:
        Pre-Quant Optimization:   Rotation
    '''
    rotation_config = RotationConfig(
        pre_quant_config_info={
            "scaling_layers": [{
                "prev_modules": ["model.embed_tokens"],
                "norm_module":
                "model.layers.0.input_layernorm",
                "next_modules": [
                    "model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj",
                    "model.layers.0.self_attn.v_proj"
                ]
            }, {
                "prev_modules": ["model.layers.0.self_attn.o_proj"],
                "norm_module": "model.layers.0.post_attention_layernorm",
                "next_modules": ["model.layers.0.mlp.up_proj", "model.layers.0.mlp.gate_proj"]
            }, {
                "prev_modules": ["model.layers.0.mlp.down_proj"],
                "norm_module":
                "model.layers.1.input_layernorm",
                "next_modules": [
                    "model.layers.1.self_attn.q_proj", "model.layers.1.self_attn.k_proj",
                    "model.layers.1.self_attn.v_proj"
                ]
            }, {
                "prev_modules": ["model.layers.1.self_attn.o_proj"],
                "norm_module": "model.layers.1.post_attention_layernorm",
                "next_modules": ["model.layers.1.mlp.up_proj", "model.layers.1.mlp.gate_proj"]
            }, {
                "prev_modules": ["model.layers.1.mlp.down_proj"],
                "norm_module":
                "model.layers.2.input_layernorm",
                "next_modules": [
                    "model.layers.2.self_attn.q_proj", "model.layers.2.self_attn.k_proj",
                    "model.layers.2.self_attn.v_proj"
                ]
            }, {
                "prev_modules": ["model.layers.2.self_attn.o_proj"],
                "norm_module": "model.layers.2.post_attention_layernorm",
                "next_modules": ["model.layers.2.mlp.up_proj", "model.layers.2.mlp.gate_proj"]
            }, {
                "prev_modules": ["model.layers.2.mlp.down_proj"],
                "norm_module":
                "model.layers.3.input_layernorm",
                "next_modules": [
                    "model.layers.3.self_attn.q_proj", "model.layers.3.self_attn.k_proj",
                    "model.layers.3.self_attn.v_proj"
                ]
            }, {
                "prev_modules": ["model.layers.3.self_attn.o_proj"],
                "norm_module": "model.layers.3.post_attention_layernorm",
                "next_modules": ["model.layers.3.mlp.up_proj", "model.layers.3.mlp.gate_proj"]
            }, {
                "prev_modules": ["model.layers.3.mlp.down_proj"],
                "norm_module":
                "model.layers.4.input_layernorm",
                "next_modules": [
                    "model.layers.4.self_attn.q_proj", "model.layers.4.self_attn.k_proj",
                    "model.layers.4.self_attn.v_proj"
                ]
            }, {
                "prev_modules": ["model.layers.4.self_attn.o_proj"],
                "norm_module": "model.layers.4.post_attention_layernorm",
                "next_modules": ["model.layers.4.mlp.up_proj", "model.layers.4.mlp.gate_proj"]
            }, {
                "prev_modules": ["model.layers.4.mlp.down_proj"],
                "norm_module":
                "model.layers.5.input_layernorm",
                "next_modules": [
                    "model.layers.5.self_attn.q_proj", "model.layers.5.self_attn.k_proj",
                    "model.layers.5.self_attn.v_proj"
                ]
            }, {
                "prev_modules": ["model.layers.5.self_attn.o_proj"],
                "norm_module": "model.layers.5.post_attention_layernorm",
                "next_modules": ["model.layers.5.mlp.up_proj", "model.layers.5.mlp.gate_proj"]
            }, {
                "prev_modules": ["model.layers.5.mlp.down_proj"],
                "norm_module":
                "model.layers.6.input_layernorm",
                "next_modules": [
                    "model.layers.6.self_attn.q_proj", "model.layers.6.self_attn.k_proj",
                    "model.layers.6.self_attn.v_proj"
                ]
            }, {
                "prev_modules": ["model.layers.6.self_attn.o_proj"],
                "norm_module": "model.layers.6.post_attention_layernorm",
                "next_modules": ["model.layers.6.mlp.up_proj", "model.layers.6.mlp.gate_proj"]
            }, {
                "prev_modules": ["model.layers.6.mlp.down_proj"],
                "norm_module":
                "model.layers.7.input_layernorm",
                "next_modules": [
                    "model.layers.7.self_attn.q_proj", "model.layers.7.self_attn.k_proj",
                    "model.layers.7.self_attn.v_proj"
                ]
            }, {
                "prev_modules": ["model.layers.7.self_attn.o_proj"],
                "norm_module": "model.layers.7.post_attention_layernorm",
                "next_modules": ["model.layers.7.mlp.up_proj", "model.layers.7.mlp.gate_proj"]
            }, {
                "prev_modules": ["model.layers.7.mlp.down_proj"],
                "norm_module":
                "model.layers.8.input_layernorm",
                "next_modules": [
                    "model.layers.8.self_attn.q_proj", "model.layers.8.self_attn.k_proj",
                    "model.layers.8.self_attn.v_proj"
                ]
            }, {
                "prev_modules": ["model.layers.8.self_attn.o_proj"],
                "norm_module": "model.layers.8.post_attention_layernorm",
                "next_modules": ["model.layers.8.mlp.up_proj", "model.layers.8.mlp.gate_proj"]
            }, {
                "prev_modules": ["model.layers.8.mlp.down_proj"],
                "norm_module":
                "model.layers.9.input_layernorm",
                "next_modules": [
                    "model.layers.9.self_attn.q_proj", "model.layers.9.self_attn.k_proj",
                    "model.layers.9.self_attn.v_proj"
                ]
            }, {
                "prev_modules": ["model.layers.9.self_attn.o_proj"],
                "norm_module": "model.layers.9.post_attention_layernorm",
                "next_modules": ["model.layers.9.mlp.up_proj", "model.layers.9.mlp.gate_proj"]
            }, {
                "prev_modules": ["model.layers.9.mlp.down_proj"],
                "norm_module":
                "model.layers.10.input_layernorm",
                "next_modules": [
                    "model.layers.10.self_attn.q_proj", "model.layers.10.self_attn.k_proj",
                    "model.layers.10.self_attn.v_proj"
                ]
            }, {
                "prev_modules": ["model.layers.10.self_attn.o_proj"],
                "norm_module": "model.layers.10.post_attention_layernorm",
                "next_modules": ["model.layers.10.mlp.up_proj", "model.layers.10.mlp.gate_proj"]
            }, {
                "prev_modules": ["model.layers.10.mlp.down_proj"],
                "norm_module":
                "model.layers.11.input_layernorm",
                "next_modules": [
                    "model.layers.11.self_attn.q_proj", "model.layers.11.self_attn.k_proj",
                    "model.layers.11.self_attn.v_proj"
                ]
            }, {
                "prev_modules": ["model.layers.11.self_attn.o_proj"],
                "norm_module": "model.layers.11.post_attention_layernorm",
                "next_modules": ["model.layers.11.mlp.up_proj", "model.layers.11.mlp.gate_proj"]
            }, {
                "prev_modules": ["model.layers.11.mlp.down_proj"],
                "norm_module":
                "model.layers.12.input_layernorm",
                "next_modules": [
                    "model.layers.12.self_attn.q_proj", "model.layers.12.self_attn.k_proj",
                    "model.layers.12.self_attn.v_proj"
                ]
            }, {
                "prev_modules": ["model.layers.12.self_attn.o_proj"],
                "norm_module": "model.layers.12.post_attention_layernorm",
                "next_modules": ["model.layers.12.mlp.up_proj", "model.layers.12.mlp.gate_proj"]
            }, {
                "prev_modules": ["model.layers.12.mlp.down_proj"],
                "norm_module":
                "model.layers.13.input_layernorm",
                "next_modules": [
                    "model.layers.13.self_attn.q_proj", "model.layers.13.self_attn.k_proj",
                    "model.layers.13.self_attn.v_proj"
                ]
            }, {
                "prev_modules": ["model.layers.13.self_attn.o_proj"],
                "norm_module": "model.layers.13.post_attention_layernorm",
                "next_modules": ["model.layers.13.mlp.up_proj", "model.layers.13.mlp.gate_proj"]
            }, {
                "prev_modules": ["model.layers.13.mlp.down_proj"],
                "norm_module":
                "model.layers.14.input_layernorm",
                "next_modules": [
                    "model.layers.14.self_attn.q_proj", "model.layers.14.self_attn.k_proj",
                    "model.layers.14.self_attn.v_proj"
                ]
            }, {
                "prev_modules": ["model.layers.14.self_attn.o_proj"],
                "norm_module": "model.layers.14.post_attention_layernorm",
                "next_modules": ["model.layers.14.mlp.up_proj", "model.layers.14.mlp.gate_proj"]
            }, {
                "prev_modules": ["model.layers.14.mlp.down_proj"],
                "norm_module":
                "model.layers.15.input_layernorm",
                "next_modules": [
                    "model.layers.15.self_attn.q_proj", "model.layers.15.self_attn.k_proj",
                    "model.layers.15.self_attn.v_proj"
                ]
            }, {
                "prev_modules": ["model.layers.15.self_attn.o_proj"],
                "norm_module": "model.layers.15.post_attention_layernorm",
                "next_modules": ["model.layers.15.mlp.up_proj", "model.layers.15.mlp.gate_proj"]
            }, {
                "prev_modules": ["model.layers.15.mlp.down_proj"],
                "norm_module":
                "model.layers.16.input_layernorm",
                "next_modules": [
                    "model.layers.16.self_attn.q_proj", "model.layers.16.self_attn.k_proj",
                    "model.layers.16.self_attn.v_proj"
                ]
            }, {
                "prev_modules": ["model.layers.16.self_attn.o_proj"],
                "norm_module": "model.layers.16.post_attention_layernorm",
                "next_modules": ["model.layers.16.mlp.up_proj", "model.layers.16.mlp.gate_proj"]
            }, {
                "prev_modules": ["model.layers.16.mlp.down_proj"],
                "norm_module":
                "model.layers.17.input_layernorm",
                "next_modules": [
                    "model.layers.17.self_attn.q_proj", "model.layers.17.self_attn.k_proj",
                    "model.layers.17.self_attn.v_proj"
                ]
            }, {
                "prev_modules": ["model.layers.17.self_attn.o_proj"],
                "norm_module": "model.layers.17.post_attention_layernorm",
                "next_modules": ["model.layers.17.mlp.up_proj", "model.layers.17.mlp.gate_proj"]
            }, {
                "prev_modules": ["model.layers.17.mlp.down_proj"],
                "norm_module":
                "model.layers.18.input_layernorm",
                "next_modules": [
                    "model.layers.18.self_attn.q_proj", "model.layers.18.self_attn.k_proj",
                    "model.layers.18.self_attn.v_proj"
                ]
            }, {
                "prev_modules": ["model.layers.18.self_attn.o_proj"],
                "norm_module": "model.layers.18.post_attention_layernorm",
                "next_modules": ["model.layers.18.mlp.up_proj", "model.layers.18.mlp.gate_proj"]
            }, {
                "prev_modules": ["model.layers.18.mlp.down_proj"],
                "norm_module":
                "model.layers.19.input_layernorm",
                "next_modules": [
                    "model.layers.19.self_attn.q_proj", "model.layers.19.self_attn.k_proj",
                    "model.layers.19.self_attn.v_proj"
                ]
            }, {
                "prev_modules": ["model.layers.19.self_attn.o_proj"],
                "norm_module": "model.layers.19.post_attention_layernorm",
                "next_modules": ["model.layers.19.mlp.up_proj", "model.layers.19.mlp.gate_proj"]
            }, {
                "prev_modules": ["model.layers.19.mlp.down_proj"],
                "norm_module":
                "model.layers.20.input_layernorm",
                "next_modules": [
                    "model.layers.20.self_attn.q_proj", "model.layers.20.self_attn.k_proj",
                    "model.layers.20.self_attn.v_proj"
                ]
            }, {
                "prev_modules": ["model.layers.20.self_attn.o_proj"],
                "norm_module": "model.layers.20.post_attention_layernorm",
                "next_modules": ["model.layers.20.mlp.up_proj", "model.layers.20.mlp.gate_proj"]
            }, {
                "prev_modules": ["model.layers.20.mlp.down_proj"],
                "norm_module":
                "model.layers.21.input_layernorm",
                "next_modules": [
                    "model.layers.21.self_attn.q_proj", "model.layers.21.self_attn.k_proj",
                    "model.layers.21.self_attn.v_proj"
                ]
            }, {
                "prev_modules": ["model.layers.21.self_attn.o_proj"],
                "norm_module": "model.layers.21.post_attention_layernorm",
                "next_modules": ["model.layers.21.mlp.up_proj", "model.layers.21.mlp.gate_proj"]
            }, {
                "prev_modules": ["model.layers.21.mlp.down_proj"],
                "norm_module":
                "model.layers.22.input_layernorm",
                "next_modules": [
                    "model.layers.22.self_attn.q_proj", "model.layers.22.self_attn.k_proj",
                    "model.layers.22.self_attn.v_proj"
                ]
            }, {
                "prev_modules": ["model.layers.22.self_attn.o_proj"],
                "norm_module": "model.layers.22.post_attention_layernorm",
                "next_modules": ["model.layers.22.mlp.up_proj", "model.layers.22.mlp.gate_proj"]
            }, {
                "prev_modules": ["model.layers.22.mlp.down_proj"],
                "norm_module":
                "model.layers.23.input_layernorm",
                "next_modules": [
                    "model.layers.23.self_attn.q_proj", "model.layers.23.self_attn.k_proj",
                    "model.layers.23.self_attn.v_proj"
                ]
            }, {
                "prev_modules": ["model.layers.23.mlp.down_proj"],
                "norm_module": "model.norm",
                "next_modules": ["lm_head"]
            }]
        })
    quant_config = Config(global_quant_config=DEFAULT_W_UINT4_PER_GROUP_CONFIG,
                          pre_quant_opt_config=rotation_config,
                          exclude=EXCLUDE_LAYERS)
    quantize_model(quant_config, model_name="Qwen/Qwen1.5-0.5B")
    # quantize_model(quant_config, multi_gpu=True)# TODO: uncomment after ROCM support multi-GPU
