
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
from quark.torch.quantization.observer.observer import PerGroupMinMaxObserver, PerTensorMinMaxObserver, PerChannelMinMaxObserver
from quark.torch import ModelExporter, import_model_info
from quark.torch.export.config.config import ExporterConfig, JsonExporterConfig
from quark.torch.export.main_export.quant_config_parser import QuantConfigParser
from safetensors.torch import load_file
import huggingface_hub
import tempfile
from pathlib import Path
from typing import Optional, List

from quark.torch.export.api import map_to_quark
from quark.torch.quantization.utils import set_op_by_name, get_op_by_name
from quark.shares.utils.testing_utils import torch_device, use_temporary_directory, retry_flaky_test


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

def quantize_model(quant_config, model_name="facebook/opt-125m", multi_gpu=False, device_map: Optional[str] = "auto"):
    # Get quantizer
    quantizer = ModelQuantizer(quant_config)

    if multi_gpu:
        model = AutoModelForCausalLM.from_pretrained(model_name,
                                                     device_map=device_map,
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

@pytest.mark.parametrize("qscheme", [
    pytest.param(qscheme, id=str(qscheme)) for qscheme in [QSchemeType.per_tensor, QSchemeType.per_channel, QSchemeType.per_group]
])
def test_int4_import(qscheme: QSchemeType):
    model_id = "facebook/opt-125m"
    qscheme_to_observer = {
        QSchemeType.per_tensor: PerTensorMinMaxObserver,
        QSchemeType.per_channel: PerChannelMinMaxObserver,
        QSchemeType.per_group: PerGroupMinMaxObserver,
    }
    qscheme_to_ch_axis = {
        QSchemeType.per_tensor: None,
        QSchemeType.per_channel: 0,
        QSchemeType.per_group: 1,
    }
    quant_spec = QuantizationSpec(dtype=Dtype.int4,
                                  qscheme=qscheme,
                                  observer_cls=qscheme_to_observer[qscheme],
                                  symmetric=True,
                                  scale_type=ScaleType.float,
                                  round_method=RoundType.half_even,
                                  is_dynamic=False,
                                  ch_axis=qscheme_to_ch_axis[qscheme],
                                  group_size=8 if qscheme == QSchemeType.per_group else None)

    quant_config = Config(global_quant_config=QuantizationConfig(weight=quant_spec))

    quant_model = quantize_model(quant_config, model_name=model_id, multi_gpu=False, device_map=None)

    with tempfile.TemporaryDirectory() as tmpdir:
        export_config = ExporterConfig(json_export_config=JsonExporterConfig(weight_format="real_quantized"))
        exporter = ModelExporter(config=export_config, export_dir=tmpdir)
        exporter.export_model_info(quant_model, quant_config=quant_config)

        with torch.no_grad():
            ref_outputs = quant_model(input_ids).to_tuple()

        config = AutoConfig.from_pretrained(tmpdir)

        original_model = AutoModelForCausalLM.from_pretrained(model_id)

        # Transformers is bit bugged with `with torch.device("meta"):` so not using it here.
        q_model = AutoModelForCausalLM.from_pretrained(model_id)
        q_model = q_model.to("meta")
        q_model = q_model.eval()

        # Non-custom config is assumed here, as the models in this test were exported with the updated serialized config.
        quant_config = Config.from_dict(config.quantization_config)

        json_export_config = JsonExporterConfig(**config.quantization_config["export"])
        custom_mode = config.quantization_config["quant_method"]

        # Step 1: Equivalent to _process_model_before_weight_loading in Transformers, inserting `ImportLinear` layers.
        map_to_quark(q_model, quant_config, json_export_config, custom_mode)

        state_dict = load_file(Path(tmpdir, "model.safetensors"))
        q_model_state_dict = q_model.state_dict()

        for key in state_dict.keys():
            assert q_model_state_dict[key].device.type == "meta"
            assert state_dict[key].dtype == q_model_state_dict[key].dtype
            assert state_dict[key].shape == q_model_state_dict[key].shape

        q_model.load_state_dict(state_dict, assign=True)

        # inv_freq is a non persistent buffer, hence not overriden with the `load_state_dict` above.
        for name, param in q_model.named_parameters():
            if param.device.type == "meta":
                assert "inv_freq" in name
                set_op_by_name(q_model, name, get_op_by_name(original_model, name))

        for name, param in q_model.named_buffers():
            if param.device.type == "meta":
                assert "inv_freq" in name
                set_op_by_name(q_model, name, get_op_by_name(original_model, name))

        q_model = q_model.to(torch_device)

        with torch.no_grad():
            outputs = q_model(input_ids).to_tuple()

        for ref_output, output in zip(ref_outputs[0], outputs[0]):
            if torch_device.type == "cpu":
                assert torch.equal(ref_output, output)
            else:
                assert torch.allclose(output, ref_output, atol=1e-4)  # This one appears not to be flaky.

@use_temporary_directory
def test_awq_import(tmpdir: str):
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
        q_model = quantize_model(quant_config, model_name=model_dir, multi_gpu=False)
        ref_outputs = q_model(input_ids).to_tuple()
        NO_MERGE_REALQ_CONFIG = JsonExporterConfig(weight_format="real_quantized", pack_method="reorder")
        config = ExporterConfig(json_export_config=NO_MERGE_REALQ_CONFIG)
        exporter = ModelExporter(config=config, export_dir=tmpdir)
        exporter.export_model_info(q_model, quant_config=quant_config)

        model = AutoModelForCausalLM.from_pretrained(model_dir)
        model.eval()
        model = model.to(torch_device)

        reload_model = import_model_info(model, model_info_dir=tmpdir)

        config = AutoConfig.from_pretrained(tmpdir)
        _ = Config.from_dict(config.quantization_config)  # Make sure the quantization config is reloadable.

        outputs = reload_model(input_ids).to_tuple()

        for ref_output, output in zip(ref_outputs[0], outputs[0]):
            assert torch.allclose(output, ref_output, atol=1e-4)  # This one appears not to be flaky.

@use_temporary_directory
@retry_flaky_test()  # Test is flaky (~1/50 fail on MI250) on GPU with max abs diff ~0.1.
def test_fp8_import(tmpdir: str):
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
        q_model = quantize_model(quant_config, model_name=model_dir, multi_gpu=False)
        ref_outputs = q_model(input_ids).to_tuple()
        NO_MERGE_REALQ_CONFIG = JsonExporterConfig(weight_format="real_quantized", pack_method="reorder")
        config = ExporterConfig(json_export_config=NO_MERGE_REALQ_CONFIG)
        exporter = ModelExporter(config=config, export_dir=tmpdir)
        exporter.export_model_info(q_model, quant_config=quant_config)

        model = AutoModelForCausalLM.from_pretrained(model_dir)
        model.eval()
        model = model.to(torch_device)
        reload_model = import_model_info(model, model_info_dir=tmpdir)

        config = AutoConfig.from_pretrained(tmpdir)
        _ = Config.from_dict(config.quantization_config)  # Make sure the quantization config is reloadable.

        outputs = reload_model(input_ids).to_tuple()

        for ref_output, output in zip(ref_outputs[0], outputs[0]):
            if torch_device.type == "cpu":
                assert torch.equal(ref_output, output)
            else:
                assert torch.allclose(output, ref_output, atol=1e-4)

@pytest.mark.parametrize("kv_cache_group", [
    pytest.param(kv_cache_group, id=str(kv_cache_group)) for kv_cache_group in [[], ["*k_proj", "*v_proj"]]
])
@retry_flaky_test()  # Test is flaky (~1/50 fail on MI250) on GPU.
def test_fp8_kv_cache_import(kv_cache_group: List[str]):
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
        q_model = quantize_model(quant_config, model_name=model_dir, multi_gpu=False)

        ref_outputs = q_model(input_ids).to_tuple()

        NO_MERGE_REALQ_CONFIG = JsonExporterConfig(weight_format="real_quantized", kv_cache_group=kv_cache_group, pack_method="reorder")
        config = ExporterConfig(json_export_config=NO_MERGE_REALQ_CONFIG)

        with tempfile.TemporaryDirectory() as tmpdir:
            exporter = ModelExporter(config=config, export_dir=tmpdir)
            exporter.export_model_info(q_model, quant_config=quant_config)

            model = AutoModelForCausalLM.from_pretrained(model_dir)
            model.eval()
            model = model.to(torch_device)
            reload_model = import_model_info(model, model_info_dir=tmpdir)

            config = AutoConfig.from_pretrained(tmpdir)
            _ = Config.from_dict(config.quantization_config)  # Make sure the quantization config is reloadable.

            outputs = reload_model(input_ids).to_tuple()

            for ref_output, output in zip(ref_outputs[0], outputs[0]):
                # When `kv_cache_group` is specified, a single scale is used for key/value linear after export,
                # which does not match the behavior prior to export.
                if len(kv_cache_group) == 0:
                    if torch_device.type == "cpu":
                        assert torch.equal(ref_output, output)
                    else:
                        assert torch.allclose(output, ref_output, atol=1e-4)


@use_temporary_directory
def test_int8_import(tmpdir: str):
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

    INT8_PER_TENSOR_CONFIG = QuantizationConfig(weight=INT8_PER_TENSER_SPEC, bias=INT8_PER_TENSER_SPEC)
    quant_config = Config(global_quant_config=INT8_PER_TENSOR_CONFIG)

    EXCLUDE_LAYERS = ["lm_head", "*.gate", "*.shared_expert_gate"]
    quant_config = replace(quant_config, exclude=EXCLUDE_LAYERS)

    with torch.inference_mode():
        q_model = quantize_model(quant_config, model_name=model_dir, multi_gpu=False)
        NO_MERGE_REALQ_CONFIG = JsonExporterConfig(weight_format="real_quantized", pack_method="reorder")
        config = ExporterConfig(json_export_config=NO_MERGE_REALQ_CONFIG)
        exporter = ModelExporter(config=config, export_dir=tmpdir)
        exporter.export_model_info(q_model, quant_config=quant_config)
        ref_outputs = q_model(input_ids).to_tuple()

        model = AutoModelForCausalLM.from_pretrained(model_dir)
        model.eval()
        model = model.to(torch_device)

        reload_model = import_model_info(model, model_info_dir=tmpdir)

        config = AutoConfig.from_pretrained(tmpdir)
        _ = Config.from_dict(config.quantization_config)  # Make sure the quantization config is reloadable.

        outputs = reload_model(input_ids).to_tuple()

        for ref_output, output in zip(ref_outputs[0], outputs[0]):
            if torch_device.type == "cpu":
                assert torch.equal(ref_output, output)
            else:
                assert torch.allclose(output, ref_output, atol=1e-4)  # This one appears not to be flaky.

@use_temporary_directory
def test_gptq_import(tmpdir: str):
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

        for ref_output, output in zip(ref_outputs[0], outputs[0]):
            assert torch.allclose(output, ref_output, atol=1e-4)  # This one appears not to be flaky.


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


# See test/test_for_torch/test_transformers.py on how to generate the reference logits used in this test.
@pytest.mark.parametrize("model_id", [
    pytest.param(model_id, id=model_id) for model_id in ["fxmarty/llama-tiny-w-int8-per-tensor", "fxmarty/llama-tiny-w-fp8-a-fp8-o-fp8", "fxmarty/llama-tiny-w-fp8-a-fp8", "fxmarty/llama-tiny-int4-per-group-sym", "fxmarty/llama-small-int4-per-group-sym-awq", "fxmarty/llama-tiny-w-int8-b-int8-per-tensor"]
])
def test_load_from_state_dict(model_id: str):
    if "awq" not in model_id:
        original_model_id = "fxmarty/tiny-llama-fast-tokenizer"
    else:
        original_model_id = "fxmarty/small-llama-testing"

    config = AutoConfig.from_pretrained(model_id)
    config_dict = config.to_dict()

    with torch.device("meta"):
        # We use attn_implementation="eager" here as the asset reference logits were originally computed without SDPA.
        model = AutoModelForCausalLM.from_pretrained(original_model_id, torch_dtype="auto", attn_implementation="eager")
    model = model.to("meta")  # Meta device loading is bugged in Transformers: https://github.com/huggingface/transformers/issues/34091

    original_model = AutoModelForCausalLM.from_pretrained(original_model_id, torch_dtype="auto", attn_implementation="eager")

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    # Non-custom config is assumed here, as the models in this test were exported with the updated serialized config.
    quant_config = Config.from_dict(config_dict["quantization_config"])

    json_export_config = JsonExporterConfig(**config_dict["quantization_config"]["export"])
    custom_mode = config_dict["quantization_config"]["quant_method"]

    # Step 1: Equivalent to _process_model_before_weight_loading in Transformers, inserting `ImportLinear` layers.
    map_to_quark(model, quant_config, json_export_config, custom_mode)

    # Step 2: load the checkpoint, equivalent to some logic in Transformers PretrainedModel.from_pretrained.
    checkpoint_path = huggingface_hub.hf_hub_download(model_id, "model.safetensors")

    state_dict = load_file(checkpoint_path)
    model_state_dict = model.state_dict()

    for key in state_dict.keys():
        assert model_state_dict[key].device.type == "meta"
        assert state_dict[key].dtype == model_state_dict[key].dtype
        assert state_dict[key].shape == model_state_dict[key].shape

    model.load_state_dict(state_dict, assign=True)

    # inv_freq is a non persistent buffer, hence not overriden with the `load_state_dict` above.
    for name, param in model.named_parameters():
        if param.device.type == "meta":
            assert "inv_freq" in name
            set_op_by_name(model, name, get_op_by_name(original_model, name))

    for name, param in model.named_buffers():
        if param.device.type == "meta":
            assert "inv_freq" in name
            set_op_by_name(model, name, get_op_by_name(original_model, name))

    inp = tokenizer("Today I am in Paris and I would like to", return_tensors="pt")

    model = model.eval()

    with torch.no_grad():
        logits_reloaded = model(**inp).logits

    ref_filename = model_id.replace("/", "-") + "_ref_output.pt"
    file_path = huggingface_hub.hf_hub_download("fxmarty/quark-assets", ref_filename)
    logits_ref = torch.load(file_path, weights_only=True)

    # We should have an exact match between the reference logits obtained from a model before serialization, and from a model after serialization and reload. However, the reference logits were taken locally and for fxmarty/llama-small-int4-per-group-sym-awq we have a small numerical difference in the CI: maxabsdiff 5.9605e-07, due to the different hardware, although the torch.equal test passes locally.
    # We may want to generate the reference logits on the fly.
    if "awq" in model_id:
        assert (logits_reloaded - logits_ref).abs().max() < 1e-6
    else:
        assert torch.equal(logits_reloaded, logits_ref)


@pytest.mark.parametrize("model_id", [
    pytest.param(model_id, id=model_id) for model_id in ["fxmarty/quark-legacy-fp8", "fxmarty/quark-legacy-awq", "fxmarty/quark-legacy-int8"]
])
def test_custom_import(model_id: str):
    if "awq" not in model_id:
        original_model_id = "fxmarty/tiny-llama-fast-tokenizer"
    else:
        original_model_id = "fxmarty/small-llama-testing"

    model = AutoModelForCausalLM.from_pretrained(original_model_id, torch_dtype="auto", attn_implementation="eager")

    model.eval()
    model = model.to(torch_device)

    custom_model_path = huggingface_hub.snapshot_download(repo_id=model_id, repo_type="model")

    _ = import_model_info(model, model_info_dir=custom_model_path)


@pytest.mark.parametrize("model_id", [
    pytest.param(model_id, id=model_id) for model_id in ["fxmarty/quark-legacy-fp8", "fxmarty/quark-legacy-awq", "fxmarty/quark-legacy-int8"]
])
def test_load_from_state_dict_custom(model_id: str):
    if "awq" not in model_id:
        original_model_id = "fxmarty/tiny-llama-fast-tokenizer"
    else:
        original_model_id = "fxmarty/small-llama-testing"

    config = AutoConfig.from_pretrained(model_id)
    config_dict = config.to_dict()

    with torch.device("meta"):
        # We use attn_implementation="eager" here as the asset reference logits were originally computed without SDPA.
        model = AutoModelForCausalLM.from_pretrained(original_model_id, torch_dtype="auto", attn_implementation="eager")
    model = model.to("meta")  # Meta device loading is bugged in Transformers: https://github.com/huggingface/transformers/issues/34091

    original_model = AutoModelForCausalLM.from_pretrained(original_model_id, torch_dtype="auto", attn_implementation="eager")

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    # Custom config is assumed here, as the models in this test were exported with custom mode (or with quark<1.0).
    quant_config = QuantConfigParser.from_custom_config(config_dict["quantization_config"], is_bias_quantized=False)

    json_export_config = JsonExporterConfig()
    custom_mode = config_dict["quantization_config"]["quant_method"]

    # Step 1: Equivalent to _process_model_before_weight_loading in Transformers, inserting `ImportLinear` layers.
    map_to_quark(model, quant_config, json_export_config, custom_mode, legacy=True)

    # Step 2: load the checkpoint, equivalent to some logic in Transformers PretrainedModel.from_pretrained.
    checkpoint_path = huggingface_hub.hf_hub_download(model_id, "model.safetensors")

    state_dict = load_file(checkpoint_path)
    model_state_dict = model.state_dict()

    for key in state_dict.keys():
        assert model_state_dict[key].device.type == "meta"
        assert model_state_dict[key].shape == state_dict[key].shape

        # No dtype check for legacy (float16 and float32 mismatch for the scale as it used to be casted to float32).

    model.load_state_dict(state_dict, assign=True)

    # inv_freq is a non persistent buffer, hence not overriden with the `load_state_dict` above.
    for name, param in model.named_parameters():
        if param.device.type == "meta":
            assert "inv_freq" in name
            set_op_by_name(model, name, get_op_by_name(original_model, name))

    for name, param in model.named_buffers():
        if param.device.type == "meta":
            assert "inv_freq" in name
            set_op_by_name(model, name, get_op_by_name(original_model, name))

    inp = tokenizer("Today I am in Paris and I would like to", return_tensors="pt")

    model = model.eval()

    with torch.no_grad():
        _ = model(**inp).logits
