#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import pytest
import torch
import torch.nn as nn
from testing_algorithms_utils import assert_non_destructive_transform

from quark.shares.utils.testing_utils import torch_device
from quark.torch.algorithm.rotation.hadamard import KNOWN_HADAMARD_MATRICES, matmul_hadU
from quark.torch.algorithm.rotation.rotation_utils import get_rotation_matrix, rotate_in_channels_, rotate_out_channels_
from quark.torch.quantization.config.config import RotationConfig

TEST_SHAPES = (
    [512, 1024, 2048, 4096, 14336]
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
def test_non_destructive_transform(rotation_size: int | None, r1: bool, r2: bool, r3: bool, r4: bool):
    if rotation_size == 32 and r3:
        pytest.skip("Custom rotation_size + r3 is not implemented")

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
        scaling_layers=scaling_layers, rotation_size=rotation_size, r1=r1, r2=r2, r3=r3, r4=r4
    )

    assert_non_destructive_transform(rotation_config)
