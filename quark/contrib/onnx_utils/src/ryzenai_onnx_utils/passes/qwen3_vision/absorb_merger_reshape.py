# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Absorb the merger Reshape into the downstream SDGemm pre-cast.

After partition the vision merger path looks like::

    SDLayerNorm -> CastAvx(bf16->float) -> Reshape -> CastAvx(float->bf16) -> SDGemm

The Reshape is a zero-compute shape reinterpretation that converts
``[1, num_patches, 1024]`` to ``[1, num_logical_patches, 4096]`` (patch
merging: every 4 adjacent patches concatenated into one).  The total
element count is identical so the underlying memory is unchanged.

SDGemm determines M/K/N from its ``input_shape`` *attribute* (not from
the tensor shape), so removing the Reshape has no effect on the kernel.

This pass deletes the Reshape and reconnects the SDGemm pre-cast to read
directly from the SDLayerNorm post-cast output.  The subsequent
``simplify_casts`` pass will then collapse the redundant
bf16->float->bf16 chain, and the DD merger can combine both groups into
a single DD node -- eliminating one NPU->CPU->NPU round-trip.
"""

from __future__ import annotations

import logging

import numpy as np
import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.matcher import get_shape
from ryzenai_onnx_utils.typing import PassOutputArgs

_logger = logging.getLogger(__name__)


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    """Remove merger Reshape between SDLayerNorm post-cast and SDGemm pre-cast."""
    reshape, cast, sdgemm = subgraph

    dsl = params.attributes.get("dynamic_shape_list", [])
    dim_map: dict[str, int] = {}
    for entry in dsl:
        dim_map.update(entry)

    try:
        in_shape = get_shape(reshape.input[0], extractor)
        out_shape = get_shape(reshape.output[0], extractor)
    except ValueError:
        return subgraph, [], None

    resolved_in = tuple(dim_map.get(d, d) if isinstance(d, str) else d for d in in_shape)
    resolved_out = tuple(dim_map.get(d, d) if isinstance(d, str) else d for d in out_shape)

    if any(isinstance(d, str) for d in (*resolved_in, *resolved_out)):
        _logger.warning("absorb_merger_reshape: unresolved dims in %s, skipping", reshape.name)
        return subgraph, [], None

    if np.prod(resolved_in) != np.prod(resolved_out):
        return subgraph, [], None

    # Bypass Reshape: connect CastAvx to Reshape's input
    cast.input[0] = reshape.input[0]

    # Return only CastAvx + SDGemm, dropping the Reshape
    return [cast, sdgemm], [], None


PATTERN = ["Reshape(?, a0)", "CastAvx(a0, a1)", "SDGemm([a1,?,?], ?)"]
REPLACEMENT = replacement
