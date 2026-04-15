#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from quark.common.utils.import_utils import is_diffusers_available
from quark.common.utils.testing_utils import use_temporary_directory
from quark.torch import ModelQuantizer, export_safetensors
from quark.torch.quantization.config.config import Int8PerTensorSpec, QConfig, QLayerConfig

if is_diffusers_available():
    from diffusers import UNet2DModel

requires_diffusers = pytest.mark.skipif(not is_diffusers_available(), reason="diffusers not installed")


def _make_tiny_unet() -> "UNet2DModel":
    """Create a minimal UNet2DModel for testing (< 1M params)."""
    return UNet2DModel(
        sample_size=32,
        in_channels=1,
        out_channels=1,
        block_out_channels=(32, 64),
        down_block_types=("DownBlock2D", "AttnDownBlock2D"),
        up_block_types=("AttnUpBlock2D", "UpBlock2D"),
    )


def _make_mock_quant_config(**overrides: object) -> SimpleNamespace:
    """Create a minimal object that quacks like QConfig for testing."""
    defaults = {"quant_method": "quark", "quant_scheme": "w_int8", "group_size": 128}
    defaults.update(overrides)
    return SimpleNamespace(to_dict=lambda: dict(defaults))


@requires_diffusers
@use_temporary_directory
def test_diffusers_export_roundtrip(tmpdir: str):
    """
    Test Features:
        Export Format:  diffusers / safetensors
        Verify exported model can be reloaded via from_pretrained.
    """
    model = _make_tiny_unet()
    original_state_dict = {k: v.clone() for k, v in model.state_dict().items()}

    export_safetensors(model, tmpdir)

    reloaded = UNet2DModel.from_pretrained(tmpdir)

    for key in original_state_dict:
        assert torch.equal(reloaded.state_dict()[key], original_state_dict[key]), f"Mismatch after reload for {key}"


@requires_diffusers
@use_temporary_directory
def test_diffusers_export_ignores_transformers_kwargs(tmpdir: str):
    """
    Test Features:
        Export Format:  diffusers / safetensors
        Verify transformers-specific kwargs do not affect diffusers export path.
    """
    model = _make_tiny_unet()
    export_safetensors(model, tmpdir, custom_mode="quark", weight_format="real_quantized", pack_method="reorder")

    filenames = {f.name for f in Path(tmpdir).iterdir()}
    assert "diffusion_pytorch_model.safetensors" in filenames


@requires_diffusers
@use_temporary_directory
def test_diffusers_export_embeds_quantization_config(tmpdir: str):
    """
    Test Features:
        Export Format:  diffusers / safetensors
        Verify quantization_config is written into config.json when model has quant_config.
    """
    model = _make_tiny_unet()
    model.quant_config = _make_mock_quant_config()  # type: ignore[attr-defined]

    export_safetensors(model, tmpdir)

    with open(Path(tmpdir) / "config.json") as f:
        config = json.load(f)

    assert "quantization_config" in config
    qc = config["quantization_config"]
    assert qc["quant_method"] == "quark"
    assert qc["quant_scheme"] == "w_int8"
    assert qc["group_size"] == 128


@requires_diffusers
@use_temporary_directory
def test_diffusers_export_no_quantization_config_when_unquantized(tmpdir: str):
    """
    Test Features:
        Export Format:  diffusers / safetensors
        Verify config.json does not contain quantization_config for un-quantized models.
    """
    model = _make_tiny_unet()
    export_safetensors(model, tmpdir)

    with open(Path(tmpdir) / "config.json") as f:
        config = json.load(f)

    assert "quantization_config" not in config


@requires_diffusers
@use_temporary_directory
def test_diffusers_export_quantized_model(tmpdir: str):
    """
    Test Features:
        Export Format:  diffusers / safetensors
        Quantize a tiny UNet with ModelQuantizer, export, and verify
        that the real QConfig serializes correctly into config.json.
    """
    model = _make_tiny_unet()

    weight_spec = Int8PerTensorSpec(
        observer_method="min_max", symmetric=True, scale_type="float", round_method="half_even", is_dynamic=False
    ).to_quantization_spec()
    quant_config = QConfig(global_quant_config=QLayerConfig(weight=weight_spec))

    quantizer = ModelQuantizer(quant_config)
    model = quantizer.quantize_model(model, dataloader=None)

    export_safetensors(model, tmpdir)

    filenames = {f.name for f in Path(tmpdir).iterdir()}
    assert "diffusion_pytorch_model.safetensors" in filenames
    assert "config.json" in filenames

    with open(Path(tmpdir) / "config.json") as f:
        config = json.load(f)

    assert "quantization_config" in config
    qc = config["quantization_config"]
    assert qc["quant_method"] == "quark"
    assert "global_quant_config" in qc
