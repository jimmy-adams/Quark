# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..builder import VitModelBase

REGISTRY: dict = {}


def register_model(model_class: VitModelBase) -> VitModelBase:
    """Register a VIT model class for strategy building."""
    global REGISTRY
    REGISTRY[model_class.model_type] = model_class
    return model_class


__all__ = ["register_model", "REGISTRY"]
