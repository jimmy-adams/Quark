# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

import enum


class VitMode(enum.Enum):
    """Execution mode for VIT (vision) partition strategy."""

    NPU_VISION = enum.auto()


class VitModel(enum.StrEnum):
    """Supported VIT model types for strategy selection."""

    AUTO = "infer_from_path"
    PHI4 = "phi-4"
    GEMMA3 = "gemma-3"
    QWEN3 = "qwen3"


from .builder import VitModelBase, get_builder  # noqa: E402 # noqa: E402

__all__ = ["VitMode", "VitModel", "get_builder", "VitModelBase"]
