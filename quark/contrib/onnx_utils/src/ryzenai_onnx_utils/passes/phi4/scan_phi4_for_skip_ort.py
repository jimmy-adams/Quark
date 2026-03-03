# Copyright (C) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.
"""
Scan pass: if the graph matches a phi4 vision pattern, replace the first node with a copy
that has a marker attribute (ryzenai_skip_ort). That triggers a save so the graph carries
the note; llm_vision.optimize() looks for the attribute and skips ORT when present.
"""

import copy

import onnx

from ryzenai_onnx_utils.typing import PassOutputArgs, ReplaceParams

# Attribute name written on one replaced node so optimize() can detect phi4 and skip ORT.
SKIP_ORT_ATTR_NAME = "ryzenai_skip_ort"

# Phi4 vision pattern: first full block from scan_dpu_subgraph.phi4_pattern so only phi4
# matches (Attention + MatMulNBits + Add + SkipLayerNorm + MLP + SkipLayerNorm).
PHI4_VISION_PATTERN = [
    "Attention([?,?,?,?,?,?],a1)",
    "MatMulNBits([a1,?,?],a2)",
    "Add([?,a2],a3)",
    "SkipLayerNormalization([?,a3,?,?],[a4,?,?,a5])",
    "MatMulNBits([a4,?,?],a6)",
    "FastGelu([a6,?],a7)",
    "MatMulNBits([a7,?,?],a8)",
    "SkipLayerNormalization([a8,a5,?,?,?],[a9,?,?,a10])",
]


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ReplaceParams,
) -> PassOutputArgs:
    # Replace with copies so subgraph != new_nodes and the model is saved; mark first node.
    new_nodes = []
    for i, node in enumerate(subgraph):
        new_node = copy.deepcopy(node)
        if i == 0:
            new_node.attribute.append(onnx.helper.make_attribute(SKIP_ORT_ATTR_NAME, 1))
        new_nodes.append(new_node)
    return new_nodes, [], None


PATTERN = PHI4_VISION_PATTERN
REPLACEMENT = replacement
