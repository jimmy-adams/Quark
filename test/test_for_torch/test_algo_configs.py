#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import pytest
from quark.torch.quantization.config.algo_configs import (
    AWQ_MAP, GPTQ_MAP, SQ_MAP,
    get_algo_config
)
from quark.torch.quantization.config.config import (
    AWQConfig, GPTQConfig, SmoothQuantConfig
)


def test_awq_map_basic():
    """Test basic AWQ_MAP functionality"""
    # Test some known models exist
    assert "llama" in AWQ_MAP
    assert "qwen" in AWQ_MAP
    assert "opt" in AWQ_MAP

    # Test configurations are AWQConfig instances
    for model_type, config in list(AWQ_MAP.items())[:3]:  # Test first 3 models
        assert isinstance(config, AWQConfig)
        assert config.name == "awq"
        assert hasattr(config, 'scaling_layers')
        assert hasattr(config, 'model_decoder_layers')


def test_gptq_map_basic():
    """Test basic GPTQ_MAP functionality"""
    # Test some known models exist
    assert "llama" in GPTQ_MAP
    assert "qwen" in GPTQ_MAP
    assert "opt" in GPTQ_MAP

    # Test configurations are GPTQConfig instances
    for model_type, config in list(GPTQ_MAP.items())[:3]:  # Test first 3 models
        assert isinstance(config, GPTQConfig)
        assert config.name == "gptq"
        assert hasattr(config, 'block_size')
        assert hasattr(config, 'inside_layer_modules')


def test_sq_map_basic():
    """Test basic SQ_MAP functionality"""
    # Test some known models exist
    assert "llama" in SQ_MAP
    assert "qwen" in SQ_MAP
    assert "opt" in SQ_MAP

    # Test configurations are SmoothQuantConfig instances
    for model_type, config in list(SQ_MAP.items())[:3]:  # Test first 3 models
        assert isinstance(config, SmoothQuantConfig)
        assert config.name == "smooth"
        assert hasattr(config, 'alpha')
        assert hasattr(config, 'scaling_layers')


def test_get_algo_config_existing():
    """Test getting algorithm configs for existing models"""
    # Test AWQ
    awq_config = get_algo_config("awq", "llama")
    assert awq_config is not None
    assert isinstance(awq_config, AWQConfig)
    assert awq_config.name == "awq"

    # Test GPTQ
    gptq_config = get_algo_config("gptq", "llama")
    assert gptq_config is not None
    assert isinstance(gptq_config, GPTQConfig)
    assert gptq_config.name == "gptq"

    # Test SmoothQuant
    sq_config2 = get_algo_config("smoothquant", "llama")
    assert sq_config2 is not None
    assert isinstance(sq_config2, SmoothQuantConfig)


def test_get_algo_config_invalid_type():
    """Test getting algorithm configs with invalid algorithm type"""
    with pytest.raises(ValueError, match="Unsupported algorithm type"):
        get_algo_config("invalid_algo", "llama")


def test_config_structure_validation():
    """Test that configurations have expected structure"""
    # Test AWQ config structure
    awq_config = AWQ_MAP["llama"]
    assert isinstance(awq_config.scaling_layers, list)
    assert isinstance(awq_config.model_decoder_layers, str)
    for layer in awq_config.scaling_layers:
        assert isinstance(layer, dict)
        assert "layers" in layer
        assert "inp" in layer

    # Test GPTQ config structure
    gptq_config = GPTQ_MAP["llama"]
    assert isinstance(gptq_config.block_size, int)
    assert gptq_config.block_size > 0
    assert isinstance(gptq_config.inside_layer_modules, list)

    # Test SQ config structure
    sq_config = SQ_MAP["llama"]
    assert isinstance(sq_config.alpha, (int, float))
    assert sq_config.alpha > 0
    assert isinstance(sq_config.scale_clamp_min, float)
    assert sq_config.scale_clamp_min > 0


def test_error_message():
    """Test that error messages contain expected specific text"""
    with pytest.raises(ValueError) as exc_info:
        get_algo_config("invalid", "llama")
    assert "Unsupported algorithm type: invalid" in str(exc_info.value)
    assert "Supported types: awq, gptq, smoothquant" in str(exc_info.value)


def test_config_consistency_across_maps():
    """Test consistency of configuration properties across maps"""
    # Test that all AWQ configs have required properties
    for model_type, config in AWQ_MAP.items():
        assert hasattr(config, 'scaling_layers'), f"AWQ {model_type} missing scaling_layers"
        assert hasattr(config, 'model_decoder_layers'), f"AWQ {model_type} missing model_decoder_layers"
        assert isinstance(config.scaling_layers, list), f"AWQ {model_type} scaling_layers not list"
        assert isinstance(config.model_decoder_layers, str), f"AWQ {model_type} model_decoder_layers not str"

    # Test that all GPTQ configs have required properties
    for model_type, config in GPTQ_MAP.items():
        assert hasattr(config, 'inside_layer_modules'), f"GPTQ {model_type} missing inside_layer_modules"
        assert hasattr(config, 'model_decoder_layers'), f"GPTQ {model_type} missing model_decoder_layers"
        assert isinstance(config.inside_layer_modules, list), f"GPTQ {model_type} inside_layer_modules not list"

    # Test that all SQ configs have required properties
    for model_type, config in SQ_MAP.items():
        assert hasattr(config, 'scaling_layers'), f"SQ {model_type} missing scaling_layers"
        assert hasattr(config, 'model_decoder_layers'), f"SQ {model_type} missing model_decoder_layers"
        assert hasattr(config, 'alpha'), f"SQ {model_type} missing alpha"
        assert hasattr(config, 'scale_clamp_min'), f"SQ {model_type} missing scale_clamp_min"
