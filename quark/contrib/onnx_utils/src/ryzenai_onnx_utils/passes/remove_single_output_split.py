# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Remove Split nodes that have only a single output (identity operation)."""

from __future__ import annotations

import logging

import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.typing import PassOutputArgs

_logger = logging.getLogger(__name__)


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    split = subgraph[0]
    if len(split.output) != 1:
        return subgraph, [], None

    _logger.debug("Removing single-output Split %s", split.name)
    return [], [], None


PATTERN = ["Split(?, ?)"]
REPLACEMENT = replacement
