# Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.


import onnx

import ryzenai_onnx_utils
import ryzenai_onnx_utils.matcher
import ryzenai_onnx_utils.partitioner
import ryzenai_onnx_utils.pattern_generator as pg
from ryzenai_onnx_utils.transform.dd import build_dd_node
from ryzenai_onnx_utils.typing import PassOutputArgs

from . import ModelType


def generate_pattern(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    params: ryzenai_onnx_utils.ReplaceParams,
) -> list[list[str]]:
    patterns = []
    hints_key = "Llama"

    # resolve main graph
    hints: dict[str, list[onnx.NodeProto]] = {"Llama": []}
    for node in extractor.graph.node:
        if node.op_type in [
            "MladfMatMul",
            "MLADFMHAROPE",
            "FLATMHATTFT",
            "MLADFADD",
            "MLADFRMSNORM",
            "SILU",
            "ELWMUL",
        ]:
            pdi_id = int(params.attributes.get("pdi_id", 0))
            if pdi_id != 0:
                ryzenai_onnx_utils.matcher.add_attribute(node, "pdi_id", int(pdi_id))
            hints["Llama"].append(node)

    engine = pg.PartitionGraph(extractor, hints, {hints_key})
    engine.partition()
    pattern_ = pg.PatternGenerator(engine)
    for pattern in pattern_.get_patterns():
        if len(pattern):
            patterns.append(pattern)
    return patterns


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    # dynamic pattern may yield overlapping subgraphs, to avoid overlapping node
    # has been deleted, so it needs to check whether the node in the graph
    if not all(node in extractor.graph.node for node in subgraph):
        return subgraph, [], None

    extra_outputs = []
    for node in subgraph:
        if node.op_type in ["MladfMatMul", "MLADFMHAROPE"]:
            output_nodes = ryzenai_onnx_utils.matcher.find_nodes_by_input(node.output[0], extractor.graph)
            if len(output_nodes) > 1:
                extra_outputs.append(node.output[0])

    for node in subgraph:
        output = node.output[0]
        output_nodes = ryzenai_onnx_utils.matcher.find_nodes_by_input(output, extractor.graph)
        if not (
            all(output_node in subgraph for output_node in output_nodes)
            or all(output_node not in subgraph for output_node in output_nodes)
        ):
            return subgraph, [], None

    dd_node = build_dd_node(
        extractor,
        subgraph,
        params,
        extra_outputs=extra_outputs,
        extra_inputs=["sequence_length"],
    )

    ryzenai_onnx_utils.matcher.add_attribute(dd_node, "input_num", len(dd_node.input) - 1)
    ryzenai_onnx_utils.matcher.add_attribute(dd_node, "seq_len", len(dd_node.input) - 1)

    # must match with ModelType enum for Llm_Prefill in dynamic_dispatch.hpp
    ryzenai_onnx_utils.matcher.add_attribute(dd_node, "model_type", int(ModelType.LLM_PREFILL))

    return [dd_node], [], None


PATTERN = generate_pattern
REPLACEMENT = replacement
