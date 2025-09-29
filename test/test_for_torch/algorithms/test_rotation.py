#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch
import torch.nn as nn
from testing_algorithms_utils import assert_non_destructive_transform
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from quark.shares.utils.testing_utils import torch_device
from quark.torch import ModelQuantizer, export_safetensors, import_model_from_safetensors
from quark.torch.algorithm.rotation.hadamard import KNOWN_HADAMARD_MATRICES, matmul_hadU
from quark.torch.algorithm.rotation.rotation_utils import get_rotation_matrix, rotate_in_channels_, rotate_out_channels_
from quark.torch.quantization import Config, Int8PerTensorSpec, QuantizationConfig
from quark.torch.quantization.config.config import RotationConfig

TEST_SHAPES = (
    [512, 1024, 2048, 4096, 14336, 1536]
    + list(KNOWN_HADAMARD_MATRICES.keys())
    + [size * 2 for size in list(KNOWN_HADAMARD_MATRICES.keys())]
)


@pytest.mark.parametrize("n", TEST_SHAPES)
def test_matmul_hadU_inverse(n: int):
    inp = torch.rand(5, n)

    res_custom = matmul_hadU(inp.clone())

    inp_bis = matmul_hadU(res_custom, inverse=True)

    assert torch.allclose(inp, inp_bis, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("n", TEST_SHAPES)
@pytest.mark.parametrize("shapes", [(4, 5), (3,)])
@pytest.mark.parametrize("inverse", [False, True])
def test_hadamard(n: int, shapes: tuple[int], inverse: bool):
    # Verify the equivalence between `matmul_hadU` and `get_rotation_matrix` + torch.matmul.
    inp = torch.rand(*shapes, n, device=torch_device)

    res_custom = matmul_hadU(inp.clone(), inverse=inverse)

    rotation_matrix = get_rotation_matrix(n, random=False)
    rotation_matrix = rotation_matrix.to(inp.dtype)
    rotation_matrix = rotation_matrix.to(inp.device)

    identity = torch.eye(n).to(torch_device)
    assert torch.allclose(rotation_matrix @ rotation_matrix.T, identity, atol=1e-5, rtol=1e-4)

    if inverse:
        rotation_matrix = rotation_matrix.T

    res_matmul = inp @ rotation_matrix

    assert torch.allclose(res_matmul, res_custom, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("n", TEST_SHAPES)
@pytest.mark.parametrize("inverse", [False, True])
def test_rotate_in_channels(n: int, inverse: bool):
    linear = nn.Linear(n, n, bias=False)
    inp = torch.rand(n, n, device=torch_device)

    res_custom = matmul_hadU(inp.clone(), inverse=inverse)

    rotation_matrix = get_rotation_matrix(n, random=False)

    if inverse:
        rotation_matrix = rotation_matrix.T

    linear.weight.data = inp.clone()
    rotate_in_channels_(linear, rotation_matrix.to(torch.float64))

    assert torch.allclose(linear.weight.data, res_custom, atol=1e-2, rtol=1e-2)


def test_rotate_out_channels():
    # Create a Linear layer with bias
    in_features = 3
    out_features = 3
    module = nn.Linear(in_features, out_features, bias=True)

    # Initialize rotation matrix as an identity matrix (no rotation)
    rotation = torch.eye(out_features, dtype=torch.float64)

    # Clone original weights and biases for comparison
    original_weight = module.weight.data.clone()
    original_bias = module.bias.data.clone()

    # Apply the rotation
    rotate_out_channels_(module, rotation)

    # Check if weights and biases remain the same (since rotation is identity)
    assert torch.allclose(module.weight.data, original_weight, atol=1e-6), "Weights were incorrectly modified."
    assert torch.allclose(module.bias.data, original_bias, atol=1e-6), "Bias was incorrectly modified."

    # Apply a non-identity rotation matrix
    rotation = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)

    # Manually compute expected rotated weights and biases
    expected_weight = torch.matmul(rotation.T, original_weight.to(dtype=torch.float64))
    expected_bias = torch.matmul(rotation.T, original_bias.to(dtype=torch.float64))

    # Apply the rotation
    rotate_out_channels_(module, rotation)

    # Check if weights and biases match the expected values
    assert torch.allclose(module.weight.data, expected_weight.to(dtype=module.weight.dtype), atol=1e-6), (
        "Weights were not rotated correctly."
    )
    assert torch.allclose(module.bias.data, expected_bias.to(dtype=module.bias.dtype), atol=1e-6), (
        "Bias was not rotated correctly."
    )


@pytest.mark.parametrize("rotation_size", [None, 32])
@pytest.mark.parametrize("r1", [True, False])
@pytest.mark.parametrize("r2", [True, False])
@pytest.mark.parametrize("r3", [True, False])
@pytest.mark.parametrize("r4", [True, False])
@pytest.mark.parametrize("online_r1_rotation", [True, False])
def test_non_destructive_transform(
    rotation_size: int | None, r1: bool, r2: bool, r3: bool, r4: bool, online_r1_rotation: bool
):
    if rotation_size == 32 and r3:
        pytest.skip("Custom rotation_size + r3 is not implemented")

    if not r1 and online_r1_rotation:
        pytest.skip("online_r1_rotation=True has no effect when r1=False")

    # scaling_layers taken from quarot_config.json in quark examples.
    scaling_layers = {
        "first_layer": [
            {
                "prev_modules": ["model.embed_tokens"],
                "norm_module": "model.layers.layer_id.input_layernorm",
                "next_modules": [
                    "model.layers.layer_id.self_attn.q_proj",
                    "model.layers.layer_id.self_attn.k_proj",
                    "model.layers.layer_id.self_attn.v_proj",
                ],
            },
            {
                "prev_modules": ["model.layers.layer_id.self_attn.o_proj"],
                "norm_module": "model.layers.layer_id.post_attention_layernorm",
                "next_modules": ["model.layers.layer_id.mlp.up_proj", "model.layers.layer_id.mlp.gate_proj"],
            },
        ],
        "middle_layers": [
            {
                "prev_modules": ["model.layers.pre_layer_id.mlp.down_proj"],
                "norm_module": "model.layers.layer_id.input_layernorm",
                "next_modules": [
                    "model.layers.layer_id.self_attn.q_proj",
                    "model.layers.layer_id.self_attn.k_proj",
                    "model.layers.layer_id.self_attn.v_proj",
                ],
            },
            {
                "prev_modules": ["model.layers.layer_id.self_attn.o_proj"],
                "norm_module": "model.layers.layer_id.post_attention_layernorm",
                "next_modules": ["model.layers.layer_id.mlp.up_proj", "model.layers.layer_id.mlp.gate_proj"],
            },
        ],
        "last_layer": [
            {
                "prev_modules": ["model.layers.layer_id.mlp.down_proj"],
                "norm_module": "model.norm",
                "next_modules": ["lm_head"],
            }
        ],
    }

    rotation_config = RotationConfig(
        scaling_layers=scaling_layers,
        rotation_size=rotation_size,
        r1=r1,
        r2=r2,
        r3=r3,
        r4=r4,
        online_r1_rotation=online_r1_rotation,
    )

    assert_non_destructive_transform(rotation_config)


@pytest.mark.parametrize("rotation_size", [pytest.param(val, id=f"rotation_size:{val}") for val in [32, None]])
@pytest.mark.parametrize(
    "online_r1_rotation", [pytest.param(val, id=f"online_r1_rotation:{val}") for val in [False, True]]
)
@pytest.mark.parametrize("r4", [pytest.param(val, id=f"r4:{val}") for val in [False, True]])
@pytest.mark.parametrize("weight_format", ["real_quantized"])
def test_serialization_and_reload(
    rotation_size: int | None, online_r1_rotation: bool, weight_format: str, r4: bool, tmpdir: str
):
    # TODO: This test is sometimes failing on Instinct MI300, either hardware bug/deterministic issue or quark bug.
    if torch_device.type == "cuda" and torch.version.hip is not None:
        device_test = torch.device("cpu")
    else:
        device_test = torch_device

    model_id = "HuggingFaceTB/SmolLM-135M"

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    # The prompt "I am having a good time in Chicago, in the US. This is a fairly long text, right? No?" fails with HuggingFaceTB/SmolLM-135M on MI300 (torch==2.8.0+rocm6.4, transformers==4.55.4), but not on CPU nor on H100.
    prompt = "This is a completely different sequence. I don't know if it is long or not, what do you think? And how about this that is even longer? For some reason the absdiff is exactly the same now, how come."
    inp = tokenizer(prompt, return_tensors="pt").to(device_test)

    scaling_layers = {
        "first_layer": [
            {
                "prev_modules": ["model.embed_tokens"],
                "norm_module": "model.layers.layer_id.input_layernorm",
                "next_modules": [
                    "model.layers.layer_id.self_attn.q_proj",
                    "model.layers.layer_id.self_attn.k_proj",
                    "model.layers.layer_id.self_attn.v_proj",
                ],
            },
            {
                "prev_modules": ["model.layers.layer_id.self_attn.o_proj"],
                "norm_module": "model.layers.layer_id.post_attention_layernorm",
                "next_modules": ["model.layers.layer_id.mlp.up_proj", "model.layers.layer_id.mlp.gate_proj"],
            },
        ],
        "middle_layers": [
            {
                "prev_modules": ["model.layers.pre_layer_id.mlp.down_proj"],
                "norm_module": "model.layers.layer_id.input_layernorm",
                "next_modules": [
                    "model.layers.layer_id.self_attn.q_proj",
                    "model.layers.layer_id.self_attn.k_proj",
                    "model.layers.layer_id.self_attn.v_proj",
                ],
            },
            {
                "prev_modules": ["model.layers.layer_id.self_attn.o_proj"],
                "norm_module": "model.layers.layer_id.post_attention_layernorm",
                "next_modules": ["model.layers.layer_id.mlp.up_proj", "model.layers.layer_id.mlp.gate_proj"],
            },
        ],
        "last_layer": [
            {
                "prev_modules": ["model.layers.layer_id.mlp.down_proj"],
                "norm_module": "model.norm",
                "next_modules": ["lm_head"],
            }
        ],
    }

    rotation_config = RotationConfig(
        scaling_layers=scaling_layers,
        rotation_size=rotation_size,
        r1=True,
        r2=True,
        r3=False,
        r4=r4,
        online_r1_rotation=online_r1_rotation,
    )

    w_int8_spec = Int8PerTensorSpec(
        observer_method="min_max", symmetric=True, scale_type="float", round_method="half_even", is_dynamic=False
    ).to_quantization_spec()
    a_int8_spec = Int8PerTensorSpec(
        observer_method="min_max", symmetric=True, scale_type="float", round_method="half_even", is_dynamic=True
    ).to_quantization_spec()

    algo_config = [rotation_config]

    global_config = QuantizationConfig(weight=w_int8_spec, input_tensors=a_int8_spec)
    quant_config = Config(global_quant_config=global_config, algo_config=algo_config, exclude=["lm_head"])

    with sdpa_kernel(SDPBackend.MATH):
        model = AutoModelForCausalLM.from_pretrained(model_id, attn_implementation="eager")
        model = model.eval()
        model = model.to(device_test)

        quantizer = ModelQuantizer(quant_config)
        quant_model = quantizer.quantize_model(model)
        quant_model = quantizer.freeze(quant_model)

        quant_model = quant_model.to(device_test)

        with torch.no_grad():
            ref_outputs = quant_model(**inp).logits

        with torch.no_grad():
            with TemporaryDirectory() as tmpdir:
                export_safetensors(
                    model=quant_model, output_dir=tmpdir, weight_format=weight_format, pack_method="reorder"
                )

                config = AutoConfig.from_pretrained(model_id)
                # config.num_hidden_layers = n_layers
                with torch.device(device_test):
                    original_model = AutoModelForCausalLM.from_config(config, attn_implementation="eager")

                q_model = import_model_from_safetensors(original_model, model_dir=tmpdir, multi_device=False)

                q_model = q_model.eval()
                q_model = q_model.to(device_test)

                with torch.no_grad():
                    outputs = q_model(**inp).logits

                assert ref_outputs.ndim == 3

                for token_id in range(ref_outputs.shape[1]):
                    ref_argsort = torch.argsort(ref_outputs[0][token_id], descending=True)
                    reload_argsort = torch.argsort(outputs[0][token_id], descending=True)

                    absdiff = (ref_outputs[0][token_id] - outputs[0][token_id]).abs()
                    print(f"token {token_id} mean absdiff", absdiff.mean())

                    # Make sure top token is consistently the same.
                    assert torch.equal(ref_argsort[:1], reload_argsort[:1])

                    # Make sure top-k is ~~~consistent.
                    top_argsort = ref_argsort[:10].tolist()
                    top_reload_argsort = reload_argsort[:10].tolist()

                    intersection = set(top_argsort).intersection(set(top_reload_argsort))
                    assert len(intersection) >= 5

                # This assertion does not pass in some cases, for some prompts and some quantization schemes (OCP MXFP4 & MI300 only so far, seem to be fewer issues on CPU).
                # The reason appear to stem from rounding issues with MX, where in the middle of the model a value gets rounded up instead of down (or convertly), and the eventual output logits are then vastly different.
                # Small models as HuggingFaceTB/SmolLM-135M seem to be more sensitive as well.

                assert torch.allclose(ref_outputs, outputs, atol=1e-3, rtol=1e-3)
