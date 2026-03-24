# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

import enum


class SDMode(enum.Enum):
    """Execution mode for SD (stable diffusion) partition strategy."""

    NPU_FUSION = enum.auto()


class SDModel(enum.StrEnum):
    """Supported SD model types for strategy selection."""

    AUTO = "infer_from_path"
    SD_UNET = "sd-unet"
    SD_DIT = "sd-dit"
    SD15_VAE_ENCODER = "sd15-vae-encoder"
    SD15_VAE_DECODER = "sd15-vae-decoder"
    SD3_VAE_ENCODER = "sd3-vae-encoder"
    SD3_VAE_DECODER = "sd3-vae-decoder"
    SD_FLUX = "flux"


from .builder import (  # noqa: E402 # noqa: E402
    SUPPORTED_SD_MODELS,
    SDModelBase,
    apply_shape_presets,
    default_partition_strategy,
    get_builder,
    infer_model_type,
    preprocess_options,
)

__all__ = [
    "SDMode",
    "SDModel",
    "SUPPORTED_SD_MODELS",
    "apply_shape_presets",
    "infer_model_type",
    "preprocess_options",
    "default_partition_strategy",
    "get_builder",
    "SDModelBase",
]
