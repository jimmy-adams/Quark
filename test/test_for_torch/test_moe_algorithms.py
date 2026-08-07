#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import sys

import pytest
import torch
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForCausalLM, Llama4Config, Llama4ForConditionalGeneration

from quark.common.utils.log import ScreenLogger
from quark.common.utils.testing_utils import (
    FROM_PRETRAINED_KWARGS,
    set_environment_variables,
    skip_if_no_gpu,
    slow_test,
    torch_device,
)
from quark.torch import ModelQuantizer
from quark.torch.quantization import (
    FP8E4M3PerTensorSpec,
    OCP_MXFP4Spec,
    Uint4PerChannelSpec,
    load_pre_optimization_config_from_file,
    load_quant_algo_config_from_file,
)
from quark.torch.quantization.config.config import GPTAQConfig, QConfig, QLayerConfig, QronosConfig, QTensorConfig
from quark.torch.quantization.config.type import Dtype
from quark.torch.quantization.observer.observer import PlaceholderObserver
from quark.torch.utils.llm import preprocess_for_quantization

logger = ScreenLogger(__name__)


@pytest.fixture(scope="module", autouse=True)
def _setup_env():
    """Set environment variables for all MoE algorithm tests."""
    with set_environment_variables(QUARK_ALGO_DEBUG="1"):
        yield


FLOAT16_SPEC = QTensorConfig(dtype=Dtype.float16, observer_cls=PlaceholderObserver)
FLOAT16_CONFIG = QLayerConfig(input_tensors=FLOAT16_SPEC, weight=FLOAT16_SPEC)
FP8_PER_TENSOR_SPEC = FP8E4M3PerTensorSpec(is_dynamic=False).to_quantization_spec()
W_FP8_A_FP8_PER_TENSOR_CONFIG = QLayerConfig(input_tensors=FP8_PER_TENSOR_SPEC, weight=FP8_PER_TENSOR_SPEC)
W_MXFP4_A_DYN_MXFP4_CONFIG = QLayerConfig(
    input_tensors=OCP_MXFP4Spec(ch_axis=-1).to_quantization_spec(),
    weight=OCP_MXFP4Spec(ch_axis=-1, is_dynamic=False).to_quantization_spec(),
)
UINT4_PER_CHANNEL_ASYM_SPEC = Uint4PerChannelSpec(ch_axis=0, is_dynamic=False).to_quantization_spec()
W_UINT4_PER_CHANNEL_ASYM_CONFIG = QLayerConfig(weight=UINT4_PER_CHANNEL_ASYM_SPEC)
sys.path.append("..")


def get_dataloader(model_name="facebook/opt-125m", device=torch_device):
    seq_length = 4
    tokenized_outputs = {}
    torch.manual_seed(42)
    tokenized_outputs["input_ids"] = torch.randint(10, (1, seq_length), device=device)
    tokenized_outputs["attention_mask"] = torch.ones((1, seq_length), dtype=torch.int64, device=device)
    calib_dataloader = DataLoader(tokenized_outputs["input_ids"].to(device))
    return calib_dataloader


def test_moe_gptq():
    # dataset
    config_path = "./test/test_for_torch/configs/moe_model/mixtral"
    dataloader = get_dataloader(config_path, torch_device)

    # original results
    config = AutoConfig.from_pretrained(config_path + "/config.json", trust_remote_code=True, **FROM_PRETRAINED_KWARGS)
    model = AutoModelForCausalLM.from_config(config=config, torch_dtype=torch.float16).to(torch_device).eval()
    logits_original = model(dataloader.dataset).logits

    # algorithm config
    algo_config = load_quant_algo_config_from_file(config_path + "/gptq_config.json")
    quant_config = QConfig(
        global_quant_config=W_UINT4_PER_CHANNEL_ASYM_CONFIG, algo_config=[algo_config], exclude=["lm_head", "*gate"]
    )

    # apply algorithm
    quantizer = ModelQuantizer(quant_config)
    model = quantizer._prepare_model(model)
    model = quantizer._apply_advanced_quant_algo(model, dataloader)

    # check results
    logits_smooth = model(dataloader.dataset).logits
    assert (logits_original - logits_smooth).abs().max().item() < 5e-3
    logger.info("MoE GPTQ is checked valid!")


def test_moe_qronos():
    # dataset
    config_path = "./test/test_for_torch/configs/moe_model/mixtral"
    dataloader = get_dataloader(config_path, torch_device)

    # original results
    config = AutoConfig.from_pretrained(config_path + "/config.json", trust_remote_code=True, **FROM_PRETRAINED_KWARGS)
    model = AutoModelForCausalLM.from_config(config=config, torch_dtype=torch.float16).to(torch_device).eval()
    logits_original = model(dataloader.dataset).logits

    # algorithm config
    algo_config = load_quant_algo_config_from_file(config_path + "/qronos_config.json")
    quant_config = QConfig(
        global_quant_config=W_UINT4_PER_CHANNEL_ASYM_CONFIG, algo_config=[algo_config], exclude=["lm_head", "*gate"]
    )

    # apply algorithm
    quantizer = ModelQuantizer(quant_config)
    model = quantizer._prepare_model(model)
    model = quantizer._apply_advanced_quant_algo(model, dataloader)

    # check results
    logits_smooth = model(dataloader.dataset).logits
    assert (logits_original - logits_smooth).abs().max().item() < 5e-3


def test_moe_gptaq():
    # dataset
    config_path = "./test/test_for_torch/configs/moe_model/mixtral"
    dataloader = get_dataloader(config_path, torch_device)

    # original results
    config = AutoConfig.from_pretrained(config_path + "/config.json", trust_remote_code=True, **FROM_PRETRAINED_KWARGS)
    model = AutoModelForCausalLM.from_config(config=config, torch_dtype=torch.float16).to(torch_device).eval()
    logits_original = model(dataloader.dataset).logits

    # algorithm config
    algo_config = load_quant_algo_config_from_file(config_path + "/gptaq_config.json")
    quant_config = QConfig(
        global_quant_config=W_UINT4_PER_CHANNEL_ASYM_CONFIG, algo_config=[algo_config], exclude=["lm_head", "*gate"]
    )

    # apply algorithm
    quantizer = ModelQuantizer(quant_config)
    model = quantizer._prepare_model(model)
    model = quantizer._apply_advanced_quant_algo(model, dataloader)

    # check results
    logits_smooth = model(dataloader.dataset).logits
    assert (logits_original - logits_smooth).abs().max().item() < 5e-3


def test_moe_awq():
    # dataset
    config_path = "./test/test_for_torch/configs/moe_model/mixtral"
    dataloader = get_dataloader(config_path, torch_device)

    # original results
    config = AutoConfig.from_pretrained(config_path + "/config.json", trust_remote_code=True, **FROM_PRETRAINED_KWARGS)
    model = AutoModelForCausalLM.from_config(config=config, torch_dtype=torch.float16).to(torch_device).eval()
    logits_original = model(dataloader.dataset).logits

    # algorithm config
    algo_config = load_quant_algo_config_from_file(config_path + "/awq_config.json")
    quant_config = QConfig(
        global_quant_config=W_UINT4_PER_CHANNEL_ASYM_CONFIG, algo_config=[algo_config], exclude=["lm_head", "*gate"]
    )

    # apply algorithm
    quantizer = ModelQuantizer(quant_config)
    model = quantizer._prepare_model(model)
    model = quantizer._apply_advanced_quant_algo(model, dataloader)

    # check results
    logits_smooth = model(dataloader.dataset).logits
    assert (logits_original - logits_smooth).abs().max().item() < 6.5e-3
    logger.info("MoE AWQ is checked valid!")


@pytest.mark.parametrize(
    "global_quant_config,model_config_name",
    [
        (W_FP8_A_FP8_PER_TENSOR_CONFIG, "config.json"),
        pytest.param(
            W_MXFP4_A_DYN_MXFP4_CONFIG,
            "config_128.json",
            marks=pytest.mark.skipif(
                not (isinstance(torch_device, torch.device) and torch_device.type == "cuda"),
                reason="MXFP4 (qdq_mxfp4) is only implemented for CUDA devices",
            ),
        ),
    ],
)
def test_moe_autosmoothquant(global_quant_config, model_config_name):
    # dataset
    config_path = "./test/test_for_torch/configs/moe_model/mixtral"
    dataloader = get_dataloader(config_path, torch_device)

    # original results
    config = AutoConfig.from_pretrained(
        config_path + "/" + model_config_name, trust_remote_code=True, **FROM_PRETRAINED_KWARGS
    )
    model = AutoModelForCausalLM.from_config(config=config, torch_dtype=torch.float16).to(torch_device).eval()
    logits_original = model(dataloader.dataset).logits

    # algorithm config
    algo_config = load_quant_algo_config_from_file(config_path + "/autosmoothquant_config.json")
    quant_config = QConfig(
        global_quant_config=global_quant_config, algo_config=[algo_config], exclude=["lm_head", "*gate"]
    )

    # apply algorithm
    quantizer = ModelQuantizer(quant_config)
    model = quantizer._prepare_model(model)
    model = quantizer._apply_advanced_quant_algo(model, dataloader)

    # check results
    logits_smooth = model(dataloader.dataset).logits
    assert (logits_original - logits_smooth).abs().max().item() < 5e-3
    logger.info("MoE AutoSmoothQuant is checked valid!")


def test_moe_smoothquant():
    # dataset
    config_path = "./test/test_for_torch/configs/moe_model/llama4"
    dataloader = get_dataloader(config_path, torch_device)

    # model
    config = Llama4Config.from_pretrained(config_path, **FROM_PRETRAINED_KWARGS)

    model = Llama4ForConditionalGeneration(config).to(torch_device).to(torch.bfloat16).eval()
    # init parameters defined using torch.empty
    gate_up_proj_init = model.language_model.model.layers[0].feed_forward.experts.gate_up_proj
    down_proj_init = model.language_model.model.layers[0].feed_forward.experts.down_proj
    gate_up_proj_init.data = torch.rand(
        gate_up_proj_init.shape, device=gate_up_proj_init.device, dtype=gate_up_proj_init.dtype
    )
    down_proj_init.data = torch.rand(down_proj_init.shape, device=down_proj_init.device, dtype=down_proj_init.dtype)
    logits_original = model(dataloader.dataset).logits

    # algorithm config
    algo_config = load_pre_optimization_config_from_file(config_path + "/smoothquant_config.json")
    quant_config = QConfig(global_quant_config=FLOAT16_CONFIG, algo_config=[algo_config], exclude=["lm_head", "*gate"])

    # algorithm
    quantizer = ModelQuantizer(quant_config)
    model = quantizer._apply_advanced_quant_algo(model, dataloader)

    # check results
    logits_smooth = model(dataloader.dataset).logits
    assert (logits_original - logits_smooth).abs().max().item() < 5e-3
    logger.info("MoE SmoothQuant is checked valid!")


OLMOE_MODEL_ID = "allenai/OLMoE-1B-7B-0924"
OLMOE_INSIDE_LAYER_MODULES = [
    "mlp.experts.*.gate_proj",
    "mlp.experts.*.up_proj",
    "mlp.experts.*.down_proj",
]


def _build_olmoe():
    torch.manual_seed(0)
    input_ids = torch.randint(1000, (1, 128), device=torch_device)
    dataloader = DataLoader(input_ids)

    model = AutoModelForCausalLM.from_pretrained(OLMOE_MODEL_ID, dtype=torch.float16, **FROM_PRETRAINED_KWARGS)
    model = model.to(torch_device).eval()
    # OLMoE ships fused experts (OlmoeExperts); split into per-expert linears so the algorithm can quantize them.
    preprocess_for_quantization(model)
    return model, dataloader


def _max_logit_err(model, dataloader, quant_config):
    with torch.no_grad():
        logits_original = model(dataloader.dataset).logits.float()
    quantizer = ModelQuantizer(quant_config)
    model = quantizer.quantize_model(model, dataloader)
    with torch.no_grad():
        logits_quant = model(dataloader.dataset).logits.float()
    return (logits_original - logits_quant).abs().max().item()


def _assert_algo_beats_rtn(algo_config):
    model, dataloader = _build_olmoe()
    rtn_config = QConfig(global_quant_config=W_UINT4_PER_CHANNEL_ASYM_CONFIG, exclude=["lm_head", "*gate"])
    err_rtn = _max_logit_err(model, dataloader, rtn_config)

    model, dataloader = _build_olmoe()
    algo_quant_config = QConfig(
        global_quant_config=W_UINT4_PER_CHANNEL_ASYM_CONFIG, algo_config=[algo_config], exclude=["lm_head", "*gate"]
    )
    err_algo = _max_logit_err(model, dataloader, algo_quant_config)

    assert err_algo < err_rtn, f"{algo_config.name} did not beat RTN: algo={err_algo:.6f} rtn={err_rtn:.6f}"
    logger.info(f"MoE {algo_config.name} beats RTN on OLMoE: algo={err_algo:.6f} < rtn={err_rtn:.6f}")


@slow_test
@skip_if_no_gpu
def test_moe_gptaq_beats_rtn():
    """GPTAQ on a real MoE checkpoint must beat round-to-nearest.

    GPTAQ runs two forward passes per block (quantized weights, then original weights) and the
    MoE router recomputes independently on each. The router-alignment fix replays the
    quantized-pass routing on the original pass so both passes agree on token->expert routing;
    without it the passes diverge on a real router. This asserts the algorithm produces lower
    quantization error than plain RTN on OLMoE.
    """
    _assert_algo_beats_rtn(
        GPTAQConfig(
            model_decoder_layers="model.layers",
            inside_layer_modules=OLMOE_INSIDE_LAYER_MODULES,
            block_size=128,
        )
    )


@slow_test
@skip_if_no_gpu
def test_moe_qronos_beats_rtn():
    """Qronos on a real MoE checkpoint must beat round-to-nearest.

    Like GPTAQ, Qronos runs a quantized pass and an original-weights pass per block and relies on
    the router-alignment fix to keep token->expert routing identical across the two. This asserts
    the algorithm produces lower quantization error than plain RTN on OLMoE.
    """
    _assert_algo_beats_rtn(
        QronosConfig(
            model_decoder_layers="model.layers",
            inside_layer_modules=OLMOE_INSIDE_LAYER_MODULES,
            block_size=128,
        )
    )
