#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""EAGLE-3 draft-head modeling, HF config, and training losses."""

from quark.experimental.speculative_decoding.eagle.config import Eagle3Config
from quark.experimental.speculative_decoding.eagle.losses import ttt_loss
from quark.experimental.speculative_decoding.eagle.modeling_eagle3 import Eagle3DraftModel

__all__ = ["Eagle3Config", "Eagle3DraftModel", "ttt_loss"]
