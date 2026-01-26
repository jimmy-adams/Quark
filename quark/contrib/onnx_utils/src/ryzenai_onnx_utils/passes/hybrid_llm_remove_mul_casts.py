# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass replaces casts auto-inserted by ORT around SILU and mul.
"""

import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.typing import PassOutputArgs, SubPass


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    new_nodes = [subgraph[1]]
    # sigmoid / gelu
    subgraph[1].input[0] = subgraph[0].input[0]
    if len(subgraph) == 6:
        # first mul
        subgraph[2].input[0] = subgraph[0].input[0]
        new_nodes.append(subgraph[2])
    # second mul
    subgraph[-2].input[1] = subgraph[-3].input[0]
    subgraph[-2].output[0] = subgraph[-1].output[0]
    new_nodes.append(subgraph[-2])

    new_tvis = []
    original_dtype = ryzenai_onnx_utils.matcher.get_dtype(subgraph[0].output[0], extractor)
    new_tvis.append(ryzenai_onnx_utils.matcher.build_tvi(subgraph[1].output[0], extractor, dtype=original_dtype))
    if len(subgraph) == 6:
        new_tvis.append(ryzenai_onnx_utils.matcher.build_tvi(subgraph[2].output[0], extractor, dtype=original_dtype))

    return new_nodes, [], new_tvis


PATTERN = [
    SubPass(
        "Sigmoid+Mul",
        ["Cast([?], [a2])", "Sigmoid(a2, a3)", "Mul([a2,a3], a4)", "Cast(?, [a5])", "Mul([a4,a5], a6)", "Cast(a6, ?)"],
    ),
    SubPass(
        "Gelu",
        ["Cast([?], [a2])", "Gelu(a2, a4)", "Cast(?, [a5])", "Mul([a4,a5], a6)", "Cast(a6, ?)"],
    ),
]
REPLACEMENT = replacement
