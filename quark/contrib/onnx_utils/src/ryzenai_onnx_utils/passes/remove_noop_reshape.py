# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Remove Reshape nodes where input and output shapes are identical (no-op)."""

from __future__ import annotations

import logging

import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.matcher import get_shape
from ryzenai_onnx_utils.typing import PassOutputArgs

_logger = logging.getLogger(__name__)


def _get_rank(name: str, extractor: onnx.utils.Extractor) -> int | None:
    """Return the tensor rank from value_info / graph inputs, or None if unknown."""
    for source in (extractor.vimap, {}):
        vi = source.get(name)
        if vi is not None:
            tt = vi.type.tensor_type
            if tt.HasField("shape"):
                return len(tt.shape.dim)
            return None

    for gi in extractor.graph.input:
        if gi.name == name:
            tt = gi.type.tensor_type
            if tt.HasField("shape"):
                return len(tt.shape.dim)
            return None

    return None


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    reshape = subgraph[0]
    try:
        in_shape = get_shape(reshape.input[0], extractor)
        out_shape = get_shape(reshape.output[0], extractor)
    except ValueError:
        return subgraph, [], None

    if in_shape != out_shape:
        return subgraph, [], None

    # get_shape returns (1,) for both scalars (rank 0) and [1] tensors (rank 1).
    # A scalar-to-[1] Reshape is NOT a no-op, so check ranks explicitly.
    in_rank = _get_rank(reshape.input[0], extractor)
    out_rank = _get_rank(reshape.output[0], extractor)
    if in_rank is not None and out_rank is not None and in_rank != out_rank:
        return subgraph, [], None

    _logger.debug("Removing no-op Reshape %s (%s)", reshape.name, in_shape)
    return [], [], None


PATTERN = ["Reshape(?, ?)"]
REPLACEMENT = replacement
