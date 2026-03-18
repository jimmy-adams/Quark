# Copyright (C) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import numpy.typing as npt
import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.typing import PassOutputArgs, SubPass


def truncate_rope_cache(cache: npt.NDArray[Any], cache_name: str, length: int) -> onnx.TensorProto:
    trunc_cache = cache[0:length, :]
    tensor = onnx.numpy_helper.from_array(trunc_cache, cache_name)
    return tensor


def get_cos_sin_cache_names(node: onnx.NodeProto) -> tuple[str, str]:
    """
    Returns the names of the cos and sin cache

    Args:
        node (onnx.NodeProto): Node to analyze

    Returns:
        tuple[str, str]: (cos, sin)
    """
    if node.op_type == "GroupQueryAttention":
        if len(node.input) < 9:
            # sin/cos cache is optional for GQA so skip if missing
            return "", ""
        return node.input[7], node.input[8]
    if node.op_type == "RotaryEmbedding":
        return node.input[2], node.input[3]
    raise ValueError(f"Unsupported node type {node.op_type} for extracting cos/sin cache names")


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    node = subgraph[0]

    new_initializers = []

    truncate_cache = params.get_bool_attr("truncate_rope_cache", False)
    if not truncate_cache:
        return subgraph, [], None

    cos_cache_name, sin_cache_name = get_cos_sin_cache_names(node)
    if not cos_cache_name:
        return subgraph, [], None

    cos_shape = ryzenai_onnx_utils.matcher.get_shape(cos_cache_name, extractor)
    total_seq_len = params.attributes.get("total_seq_len", 0)
    if total_seq_len == 0 or not isinstance(cos_shape[0], int) or cos_shape[0] <= total_seq_len:
        return subgraph, [], None

    cos_cache = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(cos_cache_name, extractor)
    sin_cache = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(sin_cache_name, extractor)
    new_initializers.append(truncate_rope_cache(cos_cache, cos_cache_name, total_seq_len))
    new_initializers.append(truncate_rope_cache(sin_cache, sin_cache_name, total_seq_len))

    return subgraph, new_initializers, None


REPLACEMENT = replacement
PATTERN = [
    SubPass("GQA", ["GroupQueryAttention([?,?,?,?,?,?,?,?,?], [?,?,?])"]),
    SubPass("RoPE", ["RotaryEmbedding([?,?,?,?], [?])"]),
]
