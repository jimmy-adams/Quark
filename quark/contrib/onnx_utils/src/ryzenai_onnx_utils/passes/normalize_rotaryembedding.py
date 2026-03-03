# Copyright (C) 2024 - 2025 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass normalizes GroupQueryAttention by adding in any optional inputs that the
downstream passes/custom ops expect. In particular, it adds the optional positions_ids,
attention_bias and head sinks if they are missing.
"""

import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.passes import global_pass


@global_pass
def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> None:
    position_ids = None
    for node in extractor.graph.node:
        if node.op_type == "RotaryEmbedding":
            if position_ids is None:
                position_ids = node.input[1]
            if node.input[1] != position_ids:
                node.input[1] = position_ids


REPLACEMENT = replacement
PATTERN = []
