# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass replaces the SkipSimplifiedLayerNormalization operator with the
custom operator SkipSimplifiedLayerNormalizationBf, wrapping activation
inputs with FP16→BF16 casts and outputs with BF16→FP16 casts.

Input/output cast indices and deduplication are handled by
``make_bf16_cast_wrapped_node`` via ``op_indices.py``.
"""

import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.passes.llm.cast_replacement import make_bf16_cast_wrapped_node
from ryzenai_onnx_utils.typing import PassOutputArgs


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    skipsimplified_node = subgraph[0]
    domain = params.get_domain(skipsimplified_node.op_type)

    new_node, cast_nodes, tvis = make_bf16_cast_wrapped_node(
        skipsimplified_node, "SkipSimplifiedLayerNormalizationBf", pass_id, domain, extractor, output_select=[0, 3]
    )

    return cast_nodes + [new_node], [], tvis


REPLACEMENT = replacement
PATTERN = [
    "SkipSimplifiedLayerNormalization([?,?], ?)",
]
