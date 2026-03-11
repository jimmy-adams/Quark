# Copyright (C) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass replaces a standard ONNX Cast operator with a CastAvx operator if the
data types are supported.
"""

import logging

import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.typing import PassOutputArgs

_logger = logging.getLogger(__name__)

CASTAVX_SUPPORTED_TYPES = {
    onnx.TensorProto.FLOAT,
    onnx.TensorProto.FLOAT16,
    onnx.TensorProto.BFLOAT16,
}


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    cast = subgraph[0]
    # Skip if dtype info is unavailable (e.g. outer-scope tensors in subgraphs)
    if (cast.input[0] not in extractor.wmap and cast.input[0] not in extractor.vimap) or (
        cast.output[0] not in extractor.wmap and cast.output[0] not in extractor.vimap
    ):
        return subgraph, [], None
    input_0 = ryzenai_onnx_utils.matcher.get_dtype(cast.input[0], extractor)
    output_0 = ryzenai_onnx_utils.matcher.get_dtype(cast.output[0], extractor)

    if input_0 in CASTAVX_SUPPORTED_TYPES and output_0 in CASTAVX_SUPPORTED_TYPES:
        _logger.debug(f"Replacing Cast {cast.name} with CastAvx to/from {input_0}")
        cast.op_type = "CastAvx"
        cast.domain = params.get_domain("CastAvx")
        return [cast], [], None
    return subgraph, [], None


PATTERN = ["Cast(?, ?)"]

REPLACEMENT = replacement
