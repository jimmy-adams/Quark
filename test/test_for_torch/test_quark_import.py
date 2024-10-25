
#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import torch
import os
import pytest
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from torch.utils.data import DataLoader
from dataclasses import replace
from quark.torch import ModelQuantizer
from quark.torch.quantization.config.config import Config, QuantizationSpec, QuantizationConfig, AWQConfig, GPTQConfig
from quark.torch.quantization.config.type import Dtype, QSchemeType, ScaleType, RoundType
from quark.torch.quantization.observer.observer import PerGroupMinMaxObserver, PerTensorMinMaxObserver
from quark.torch import ModelExporter, import_model_info
from quark.torch.export.config.config import ExporterConfig, JsonExporterConfig

from quark.shares.utils.testing_utils import torch_device
from quark.torch.export.main_export.quant_config_parser import QuantConfigParser
import huggingface_hub
import tempfile


model_dir = "facebook/opt-125m"
torch.manual_seed(42)
input_ids = torch.randint(0, 1024, (1, 10)).to(torch_device)

GPTQ_CONFIG = GPTQConfig(model_decoder_layers="model.decoder.layers", inside_layer_modules=["self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj", "self_attn.out_proj", "fc1", "fc2"])

UINT4_PER_GROUP_ASYM_SPEC = QuantizationSpec(dtype=Dtype.uint4, observer_cls=PerGroupMinMaxObserver, symmetric=False, scale_type=ScaleType.float, round_method=RoundType.half_even, qscheme=QSchemeType.per_group, ch_axis=1, is_dynamic=False, group_size=32)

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

def test_awq_import():
    '''
    Test Features:
        Import Format:            Json-safetensors
        Quantization Method:      AWQ
    '''
    AWQ_CONFIG = AWQConfig(
        scaling_layers=[
            {
                "prev_op": "self_attn_layer_norm",
                "layers": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
                "inp": "self_attn.q_proj",
                "module2inspect": "self_attn"
            },
            {
                "prev_op": "self_attn.v_proj",
                "layers": ["self_attn.out_proj"],
                "inp": "self_attn.out_proj"
            },
            {
                "prev_op": "final_layer_norm",
                "layers": ["fc1"],
                "inp": "fc1"
            },
            {
                "prev_op": "fc1",
                "layers": ["fc2"],
                "inp": "fc2"
            }
        ],
        model_decoder_layers="model.decoder.layers"
    )
    EXCLUDE_LAYERS = ["lm_head"]

    W_UINT4_PER_GROUP_CONFIG = QuantizationConfig(weight=UINT4_PER_GROUP_ASYM_SPEC)
    quant_config = Config(global_quant_config=W_UINT4_PER_GROUP_CONFIG, algo_config=AWQ_CONFIG, exclude=EXCLUDE_LAYERS)
    with torch.inference_mode():
        export_path = "./smoke_test_output"
        q_model = quantize_model(quant_config, model_name=model_dir, multi_gpu=False)
        ref_outputs = q_model(input_ids).to_tuple()
        NO_MERGE_REALQ_CONFIG = JsonExporterConfig(weight_format="real_quantized",
                                                   pack_method="reorder")
        config = ExporterConfig(json_export_config=NO_MERGE_REALQ_CONFIG)
        exporter = ModelExporter(config=config, export_dir=export_path)
        exporter.export_model_info(q_model, quant_config=quant_config)

        model = AutoModelForCausalLM.from_pretrained(model_dir)
        model.eval()
        model = model.to(torch_device)
        import_dir = "./smoke_test_output"
        reload_model = import_model_info(model, model_info_dir=import_dir)

        config = AutoConfig.from_pretrained(import_dir)
        _ = Config.from_dict(config.quantization_config)  # Make sure the quantization config is reloadable.

        outputs = reload_model(input_ids).to_tuple()

        for ref_output, output in zip(ref_outputs, outputs):
            torch.testing.assert_close(
                ref_output, output, equal_nan=True, rtol=1e-1, atol=1e-1
            )
        if os.path.isdir(import_dir):
            try:
                os.rmdir(import_dir)
            except OSError as e:
                pass

        if os.path.isdir(export_path):
            try:
                os.rmdir(export_path)
            except OSError as e:
                pass

def test_fp8_import():
    '''
    Test Features:
        Import Format:            Json-safetensors
        Quantization Method:      FP8
    '''
    FP8_PER_TENSOR_SPEC = QuantizationSpec(dtype=Dtype.fp8_e4m3,
                                           qscheme=QSchemeType.per_tensor,
                                           observer_cls=PerTensorMinMaxObserver,
                                           is_dynamic=False)

    EXCLUDE_LAYERS = ["lm_head"]

    W_FP8_A_FP8_OFP8_PER_TENSOR_CONFIG = QuantizationConfig(input_tensors=FP8_PER_TENSOR_SPEC,
                                                            weight=FP8_PER_TENSOR_SPEC,
                                                            output_tensors=FP8_PER_TENSOR_SPEC)
    quant_config = Config(global_quant_config=W_FP8_A_FP8_OFP8_PER_TENSOR_CONFIG, exclude=EXCLUDE_LAYERS)
    with torch.inference_mode():
        export_path = "./smoke_test_output"
        q_model = quantize_model(quant_config, model_name=model_dir, multi_gpu=False)
        ref_outputs = q_model(input_ids).to_tuple()
        NO_MERGE_REALQ_CONFIG = JsonExporterConfig(weight_format="real_quantized",
                                                   pack_method="reorder")
        config = ExporterConfig(json_export_config=NO_MERGE_REALQ_CONFIG)
        exporter = ModelExporter(config=config, export_dir=export_path)
        exporter.export_model_info(q_model, quant_config=quant_config)

        model = AutoModelForCausalLM.from_pretrained(model_dir)
        model.eval()
        model = model.to(torch_device)
        import_dir = "./smoke_test_output"
        reload_model = import_model_info(model, model_info_dir=import_dir)

        config = AutoConfig.from_pretrained(import_dir)
        _ = Config.from_dict(config.quantization_config)  # Make sure the quantization config is reloadable.

        outputs = reload_model(input_ids).to_tuple()

        for ref_output, output in zip(ref_outputs, outputs):
            torch.testing.assert_close(
                ref_output, output, equal_nan=True, rtol=1e-1, atol=1e-1
            )

        if os.path.isdir(import_dir):
            try:
                os.rmdir(import_dir)
            except OSError as e:
                pass

        if os.path.isdir(export_path):
            try:
                os.rmdir(export_path)
            except OSError as e:
                pass


def test_fp8_kv_cache_import():
    '''
    Test Features:
        Import Format:            Json-safetensors
        Quantization Method:      FP8 KV_Cache_FP8
    '''
    FP8_PER_TENSOR_SPEC = QuantizationSpec(dtype=Dtype.fp8_e4m3,
                                           qscheme=QSchemeType.per_tensor,
                                           observer_cls=PerTensorMinMaxObserver,
                                           is_dynamic=False)

    EXCLUDE_LAYERS = ["lm_head"]

    W_FP8_A_FP8_PER_TENSOR_CONFIG = QuantizationConfig(input_tensors=FP8_PER_TENSOR_SPEC,
                                                       weight=FP8_PER_TENSOR_SPEC)
    layer_quant_config = {
            "*v_proj":
            QuantizationConfig(input_tensors=FP8_PER_TENSOR_SPEC,
                               weight=FP8_PER_TENSOR_SPEC,
                               output_tensors=FP8_PER_TENSOR_SPEC),
            "*k_proj":
            QuantizationConfig(input_tensors=FP8_PER_TENSOR_SPEC,
                               weight=FP8_PER_TENSOR_SPEC,
                               output_tensors=FP8_PER_TENSOR_SPEC),
    }

    quant_config = Config(global_quant_config=W_FP8_A_FP8_PER_TENSOR_CONFIG,
                          layer_quant_config=layer_quant_config,
                          exclude=EXCLUDE_LAYERS)

    with torch.inference_mode():
        export_path = "./smoke_test_output"
        q_model = quantize_model(quant_config, model_name=model_dir, multi_gpu=False)
        ref_outputs = q_model(input_ids).to_tuple()
        NO_MERGE_REALQ_CONFIG = JsonExporterConfig(weight_format="real_quantized",
                                                   kv_cache_group=["*k_proj", "*v_proj"],
                                                   pack_method="reorder")
        config = ExporterConfig(json_export_config=NO_MERGE_REALQ_CONFIG)
        exporter = ModelExporter(config=config, export_dir=export_path)
        exporter.export_model_info(q_model, quant_config=quant_config)

        model = AutoModelForCausalLM.from_pretrained(model_dir)
        model.eval()
        model = model.to(torch_device)
        import_dir = "./smoke_test_output"
        reload_model = import_model_info(model, model_info_dir=import_dir)

        config = AutoConfig.from_pretrained(import_dir)
        _ = Config.from_dict(config.quantization_config)  # Make sure the quantization config is reloadable.

        outputs = reload_model(input_ids).to_tuple()
        for ref_output, output in zip(ref_outputs, outputs):
            torch.testing.assert_close(
                ref_output, output, equal_nan=True, rtol=1e-0, atol=1e-0
            )

        if os.path.isdir(import_dir):
            try:
                os.rmdir(import_dir)
            except OSError as e:
                pass

        if os.path.isdir(export_path):
            try:
                os.rmdir(export_path)
            except OSError as e:
                pass

def test_int8_import():
    '''
    Test Features:
        Import Format:            Json-safetensors
        Quantization Method:      INT8
    '''
    INT8_PER_TENSER_SPEC = QuantizationSpec(dtype=Dtype.int8,
                                            qscheme=QSchemeType.per_tensor,
                                            observer_cls=PerTensorMinMaxObserver,
                                            symmetric=True,
                                            scale_type=ScaleType.float,
                                            round_method=RoundType.half_even,
                                            is_dynamic=False)

    INT8_PER_TENSOR_CONFIG = QuantizationConfig(bias=INT8_PER_TENSER_SPEC)
    quant_config = Config(global_quant_config=INT8_PER_TENSOR_CONFIG)

    EXCLUDE_LAYERS = ["lm_head", "*.gate", "*.shared_expert_gate"]
    quant_config = replace(quant_config, exclude=EXCLUDE_LAYERS)

    with torch.inference_mode():
        export_path = "./smoke_test_output"
        q_model = quantize_model(quant_config, model_name=model_dir, multi_gpu=False)
        NO_MERGE_REALQ_CONFIG = JsonExporterConfig(weight_format="real_quantized",
                                                   pack_method="reorder")
        config = ExporterConfig(json_export_config=NO_MERGE_REALQ_CONFIG)
        exporter = ModelExporter(config=config, export_dir=export_path)
        exporter.export_model_info(q_model, quant_config=quant_config)
        ref_outputs = q_model(input_ids).to_tuple()

        model = AutoModelForCausalLM.from_pretrained(model_dir)
        model.eval()
        model = model.to(torch_device)

        import_dir = "./smoke_test_output"
        reload_model = import_model_info(model, model_info_dir=import_dir)

        config = AutoConfig.from_pretrained(import_dir)
        _ = Config.from_dict(config.quantization_config)  # Make sure the quantization config is reloadable.

        outputs = reload_model(input_ids).to_tuple()

        for ref_output, output in zip(ref_outputs, outputs):
            torch.testing.assert_close(
                ref_output, output, equal_nan=True, rtol=1e-0, atol=1e-0
            )

        if os.path.isdir(import_dir):
            try:
                os.rmdir(import_dir)
            except OSError as e:
                pass

        if os.path.isdir(export_path):
            try:
                os.rmdir(export_path)
            except OSError as e:
                pass

def test_gptq_import():
    '''
    Test Features:
        Import Format:            Json-safetensors
        Quantization Method:      GPTQ
    '''
    W_UINT4_PER_GROUP_CONFIG = QuantizationConfig(weight=UINT4_PER_GROUP_ASYM_SPEC)
    quant_config = Config(global_quant_config=W_UINT4_PER_GROUP_CONFIG, algo_config=GPTQ_CONFIG)

    EXCLUDE_LAYERS = ["lm_head", "*.gate", "*.shared_expert_gate"]
    quant_config = replace(quant_config, exclude=EXCLUDE_LAYERS)

    with torch.inference_mode():
        with tempfile.TemporaryDirectory() as tmpdir:
            q_model = quantize_model(quant_config, model_name=model_dir, multi_gpu=False)
            NO_MERGE_REALQ_CONFIG = JsonExporterConfig(weight_format="real_quantized",
                                                       pack_method="reorder")
            config = ExporterConfig(json_export_config=NO_MERGE_REALQ_CONFIG)
            exporter = ModelExporter(config=config, export_dir=tmpdir)
            exporter.export_model_info(q_model, quant_config=quant_config)

            config = AutoConfig.from_pretrained(tmpdir)
            _ = Config.from_dict(config.quantization_config)  # Make sure the quantization config is reloadable.

            ref_outputs = q_model(input_ids).to_tuple()

            model = AutoModelForCausalLM.from_pretrained(model_dir)
            model.eval()
            model = model.to(torch_device)

            reload_model = import_model_info(model, model_info_dir=tmpdir)
            outputs = reload_model(input_ids).to_tuple()

            for ref_output, output in zip(ref_outputs, outputs):
                torch.testing.assert_close(
                    ref_output, output, equal_nan=True, rtol=1e-0, atol=1e-0
                )

def test_multi_safetensors_load():
    from quark.torch.export.main_import.safetensors_loader import SafetensorsLoader
    script_dir = os.path.dirname(__file__)

    safetensors_dir = os.path.join(script_dir, "simple_model")
    loader = SafetensorsLoader(safetensors_dir, "quark")
    assert(len(loader.state_dict) == 10)


@pytest.mark.parametrize("model_id", [
    pytest.param(model_id, id=model_id) for model_id in ["amd/Meta-Llama-3.1-8B-Instruct-FP8-KV", "fxmarty/dummy-config-awq"]
])
def test_custom_config_remap(model_id: str):
    hf_config = AutoConfig.from_pretrained(model_id)

    _ = QuantConfigParser.from_custom_config(hf_config.quantization_config, is_bias_quantized=False)


@pytest.mark.parametrize("model_id", [
    pytest.param(model_id, id=model_id) for model_id in ["fxmarty/quark-legacy-fp8", "fxmarty/quark-legacy-awq", "fxmarty/quark-legacy-int8"]
])
def test_legacy_import(model_id: str):
    if "awq" not in model_id:
        original_model_id = "fxmarty/tiny-llama-fast-tokenizer"
    else:
        original_model_id = "fxmarty/small-llama-testing"

    model = AutoModelForCausalLM.from_pretrained(original_model_id, torch_dtype="auto", attn_implementation="eager")

    model.eval()
    model = model.to(torch_device)

    custom_model_path = huggingface_hub.snapshot_download(repo_id=model_id, repo_type="model")

    _ = import_model_info(model, model_info_dir=custom_model_path)
