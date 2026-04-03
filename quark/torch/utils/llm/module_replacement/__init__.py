#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from quark.common.utils.import_utils import (
    is_transformers_available,
    is_transformers_version_higher_or_equal,
)

from .preprocess_registry import preprocess_for_quantization

__all__ = ["preprocess_for_quantization"]


if is_transformers_available() and is_transformers_version_higher_or_equal("5.0.0"):
    from .quark_experts import QuarkQwen3MoeExperts, QuarkQwen3MoeTopKRouter

    __all__ += [
        "QuarkQwen3MoeExperts",
        "QuarkQwen3MoeTopKRouter",
    ]
