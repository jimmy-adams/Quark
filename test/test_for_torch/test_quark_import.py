
#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import torch
import os
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.utils.data import DataLoader
from quark.torch import ModelQuantizer
from quark.torch.quantization.config.config import Config, QuantizationSpec, QuantizationConfig, AWQConfig
from quark.torch.quantization.config.type import Dtype, QSchemeType, ScaleType, RoundType
from quark.torch.quantization.observer.observer import PerGroupMinMaxObserver, PerTensorMinMaxObserver
from quark.torch import ModelExporter, import_model_info
from quark.torch.export.config.custom_config import DEFAULT_EXPORTER_CONFIG, EMPTY_EXPORTER_CONFIG


default_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_dir = "facebook/opt-125m"

def get_dataloader(model_name="facebook/opt-125m", device=default_device):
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
        model = model.to(default_device)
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
    UINT4_PER_GROUP_ASYM_SPEC = QuantizationSpec(dtype=Dtype.uint4,
                                                 observer_cls=PerGroupMinMaxObserver,
                                                 symmetric=False,
                                                 scale_type=ScaleType.float,
                                                 round_method=RoundType.half_even,
                                                 qscheme=QSchemeType.per_group,
                                                 ch_axis=1,
                                                 is_dynamic=False,
                                                 group_size=32)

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
        input_ids = torch.randint(0, 1024, (1, 10)).to(default_device)
        ref_outputs = q_model(input_ids).to_tuple()
        exporter = ModelExporter(config=DEFAULT_EXPORTER_CONFIG, export_dir=export_path)
        exporter.export_model_info(q_model, quant_config=quant_config)

        model = AutoModelForCausalLM.from_pretrained(model_dir)
        model.eval()
        model = model.to(default_device)
        import_dir = "./smoke_test_output/json_safetensors"
        reload_model = import_model_info(model, model_info_dir=import_dir)
        outputs = reload_model(input_ids).to_tuple()

        for ref_output, output in zip(ref_outputs, outputs):
            torch.testing.assert_close(
                ref_output, output, equal_nan=True, rtol=1e-3, atol=1e-3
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
        input_ids = torch.randint(0, 1024, (1, 10)).to(default_device)
        ref_outputs = q_model(input_ids).to_tuple()
        exporter = ModelExporter(config=EMPTY_EXPORTER_CONFIG, export_dir=export_path)
        exporter.export_model_info(q_model, quant_config=quant_config)

        model = AutoModelForCausalLM.from_pretrained(model_dir)
        model.eval()
        model = model.to(default_device)
        import_dir = "./smoke_test_output/json_safetensors"
        reload_model = import_model_info(model, model_info_dir=import_dir)
        outputs = reload_model(input_ids).to_tuple()

        for ref_output, output in zip(ref_outputs, outputs):
            torch.testing.assert_close(
                ref_output, output, equal_nan=True, rtol=1e-3, atol=1e-3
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
    INT8_PER_TENSOR_SPEC = QuantizationSpec(dtype=Dtype.int8,
                                            observer_cls=PerTensorMinMaxObserver,
                                            symmetric=True,
                                            scale_type=ScaleType.float,
                                            round_method=RoundType.half_even,
                                            qscheme=QSchemeType.per_tensor,
                                            is_dynamic=False)

    EXCLUDE_LAYERS = ["lm_head"]

    W_INT8_A_INT8_B_INT8_PER_TENSOR_CONFIG = QuantizationConfig(bias=INT8_PER_TENSOR_SPEC)
    quant_config = Config(global_quant_config=W_INT8_A_INT8_B_INT8_PER_TENSOR_CONFIG, exclude=EXCLUDE_LAYERS)
    with torch.inference_mode():
        export_path = "./smoke_test_output"
        q_model = quantize_model(quant_config, model_name=model_dir, multi_gpu=False)
        input_ids = torch.randint(0, 1024, (1, 10)).to(default_device)
        ref_outputs = q_model(input_ids).to_tuple()
        exporter = ModelExporter(config=EMPTY_EXPORTER_CONFIG, export_dir=export_path)
        exporter.export_model_info(q_model, quant_config=quant_config)

        model = AutoModelForCausalLM.from_pretrained(model_dir)
        model.eval()
        model = model.to(default_device)
        import_dir = "./smoke_test_output/json_safetensors"
        reload_model = import_model_info(model, model_info_dir=import_dir)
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

def test_multi_safetensors_load():
    from quark.torch.export.main_import.safetensors_loader import SafetensorsLoader
    script_dir = os.path.dirname(__file__)

    safetensors_dir = os.path.join(script_dir, "simple_model")
    loader = SafetensorsLoader(safetensors_dir, "quark")
    assert(len(loader.state_dict) == 10)
