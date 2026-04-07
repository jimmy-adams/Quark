#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Registry for preprocess: maps HF module type -> Quark/replacement class."""

from collections.abc import Callable
from typing import Any

import torch.nn as nn

from quark.common.utils.import_utils import is_transformers_available
from quark.common.utils.log import ScreenLogger

from ...torch_utils import setattr_recursive

if is_transformers_available():
    from transformers.models.dbrx.modeling_dbrx import DbrxRouter  # type: ignore[attr-defined]

logger = ScreenLogger(__name__)


# HF module type -> replacement class (QuarkXxx or DbrxExperts_).
PREPROCESS_REGISTRY: dict[type[nn.Module], type[nn.Module]] = {}


def register_quark_preprocess(hf_module_type: type[nn.Module]) -> Callable[[type[Any]], type[Any]]:
    """Decorator to register a Quark class for hf_module_type. model_type inferred from module path."""

    def decorator(cls: type[Any]) -> type[Any]:
        """Register cls in PREPROCESS_REGISTRY for hf_module_type and return cls unchanged."""
        PREPROCESS_REGISTRY[hf_module_type] = cls
        return cls

    return decorator


def _prepare_for_moe_quant(model: nn.Module) -> None:
    """
    Internal: Traverse named_modules, when PREPROCESS_REGISTRY is hit, replace module via QuarkXxx.from_hf.
    """
    config = getattr(model, "config", None)
    if config is None:
        logger.warning("Model has no config; skipping MoE preprocess")
        return
    model_type = config.model_type

    if model_type in ["qwen3_5", "glm4_moe_lite", "glm_moe_dsa", "glm4_moe"]:
        raise ValueError(
            f"The quantization of MoE layer for model architecture {model_type} is not yet supported in Quark."
        )

    for name, module in model.named_modules(remove_duplicate=False):
        module_type = type(module)
        replacement_class = PREPROCESS_REGISTRY.get(module_type)
        if replacement_class is None:
            continue

        try:
            if isinstance(module, DbrxRouter):
                new_module = replacement_class.from_hf(module, model_hidden_size=model.config.d_model)
            else:
                new_module = replacement_class.from_hf(module)
            setattr_recursive(model, name, new_module)
            logger.debug(f"Preprocessed {name} ({module_type.__name__} -> {type(new_module).__name__})")
        except Exception as e:
            logger.error(f"Preprocess failed for {name} ({module_type.__name__}): {e}")
            raise


def preprocess_for_quantization(
    model: nn.Module,
    moe_quant: bool = False,
) -> None:
    """
    Transform modules in-place for quantization (fused params → per-expert nn.Linear).
    High-level entry point; users should call this.

    Args:
        model: The model to preprocess.
        moe_quant: If True, run MoE prepare logic (unsupported check + registry handlers).
                   If False, no-op.
    """
    if moe_quant:
        _prepare_for_moe_quant(model)
