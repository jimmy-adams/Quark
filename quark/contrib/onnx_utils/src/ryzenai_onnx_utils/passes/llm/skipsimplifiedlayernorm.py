# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass infers a SkipSimplifiedLayerNorm node from an Add + LayerNormalization
pattern
"""

import logging

import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.typing import PassOutputArgs

_logger = logging.getLogger(__name__)


# We only need to identify which Add input comes from the preceding MatMul.
# The other input may be a graph input / initializer and have no producer node.
def analyze_add_inputs(add_node: onnx.NodeProto, extractor: onnx.utils.Extractor):
    producers_0 = ryzenai_onnx_utils.matcher.find_nodes_by_output(add_node.input[0], extractor.graph)
    producers_1 = ryzenai_onnx_utils.matcher.find_nodes_by_output(add_node.input[1], extractor.graph)
    parent_0 = producers_0[0] if producers_0 else None
    parent_1 = producers_1[0] if producers_1 else None

    def _is_matmul(node: onnx.NodeProto | None) -> bool:
        return node is not None and ("MatMul" in node.op_type)

    # We only need to identify which Add input comes from the preceding MatMul.
    # The other input may be a graph input / initializer and have no producer node.
    if _is_matmul(parent_0):
        # matmul_index = 0, feed_forward_index = 1
        return 0, 1
    if _is_matmul(parent_1):
        # matmul_index = 1, feed_forward_index = 0
        return 1, 0
    if parent_0 is None or parent_1 is None:
        _logger.debug(
            "Add %s has an input with no producer node (graph input or initializer), skipping",
            add_node.name,
        )
    else:
        _logger.debug("Add has no inputs from a MatMul, skipping %s", add_node.name)
    return None, None


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    add_node = subgraph[0]
    layernorm_node = subgraph[1]

    matmul_index, feed_forward_index = analyze_add_inputs(add_node, extractor)
    if matmul_index is None or feed_forward_index is None:
        return subgraph, [], None

    new_node = onnx.helper.make_node(
        "SkipSimplifiedLayerNormalization",
        inputs=[
            add_node.input[feed_forward_index],
            add_node.input[matmul_index],
            layernorm_node.input[1],
        ],
        outputs=[layernorm_node.output[0], "", "", add_node.output[0]],
        name=layernorm_node.name,
        domain="com.microsoft",
    )

    # default value comes from onnx LayerNormalization operator
    epsilon = ryzenai_onnx_utils.matcher.get_attribute(layernorm_node, "epsilon", 1e-05)
    ryzenai_onnx_utils.matcher.add_attribute(new_node, "epsilon", epsilon)

    return [new_node], [], None


PATTERN = [
    "Add([?,?], [a1])",
    "SimplifiedLayerNormalization([a1,?], [?])",
]
REPLACEMENT = replacement
