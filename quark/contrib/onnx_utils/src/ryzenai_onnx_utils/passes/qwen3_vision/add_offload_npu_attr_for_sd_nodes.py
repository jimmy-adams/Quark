# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
Global pass: add offload_npu attribute (value 1) to every SD node in the graph.
Used by hybrid_llm_vision_to_dd so those nodes can be offloaded to NPU.
"""

import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.passes import global_pass
from ryzenai_onnx_utils.typing import PatternType


@global_pass
def add_offload_npu_attr_for_sd_nodes(
    extractor: onnx.utils.Extractor,
    _pass_id: str,
    _subgraph: list[onnx.NodeProto],
    _params: ryzenai_onnx_utils.ReplaceParams,
) -> None:
    """Add offload_npu=1 attribute to every SD-prefixed node."""
    for node in extractor.model.graph.node:
        if node.op_type.startswith("SD"):
            ryzenai_onnx_utils.matcher.add_attribute(node, "offload_npu", 1)


PATTERN: PatternType = []
REPLACEMENT = add_offload_npu_attr_for_sd_nodes
