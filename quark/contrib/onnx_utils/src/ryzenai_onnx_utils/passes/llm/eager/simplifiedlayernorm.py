# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass replaces the SimplifiedLayerNormalization operator with a custom
operator SLRN.
"""

import onnx

import ryzenai_onnx_utils.matcher
import ryzenai_onnx_utils.transform.hybrid_llm as hybrid_llm
from ryzenai_onnx_utils.passes.llm.cast_replacement import make_bf16_cast_wrapped_node
from ryzenai_onnx_utils.typing import PassOutputArgs


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    simplified_node = subgraph[0]
    domain = params.get_domain(simplified_node.op_type)
    input_name = hybrid_llm.get_input_ids_name(extractor.graph, params.attributes)

    skip_first_slrn = params.get_bool_attr("skip_first_slrn", True)
    if skip_first_slrn:
        # some models, e.g. gemma2-2b, have Gather -> Mul -> SLRN
        is_gather_child = ryzenai_onnx_utils.matcher.has_parent_node(
            simplified_node, extractor.graph, op_type="Gather", node_name=input_name, max_depth=3
        )
        if is_gather_child:
            # Skip replacing the first SLRN after a Gather because of observed accuracy issues when this
            # is offloaded to NPU e.g. on Qwen2.5-7B hybrid and others potentially.
            return subgraph, [], []

    new_node, cast_nodes, tvis = make_bf16_cast_wrapped_node(simplified_node, "SLRN", pass_id, domain, extractor)

    gamma_weights = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(simplified_node.input[1], extractor)

    shape = [0, -1, gamma_weights.shape[0]]

    ryzenai_onnx_utils.matcher.add_attribute(new_node, "shape_in", shape)
    ryzenai_onnx_utils.matcher.add_attribute(new_node, "shape_out", shape)

    ryzenai_onnx_utils.matcher.add_attribute(new_node, "mladf_version", params.attributes["mladf_version"])

    return cast_nodes + [new_node], [], tvis


REPLACEMENT = replacement
PATTERN = [
    "SimplifiedLayerNormalization([?,?], ?)",
]
