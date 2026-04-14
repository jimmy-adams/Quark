# Copyright (C) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass replaces MatMulNBits nodes with a custom op for MatMulNBits.
"""

import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.passes.llm.cast_replacement import make_bf16_cast_wrapped_node
from ryzenai_onnx_utils.passes.llm.prune_logits import prune_config
from ryzenai_onnx_utils.typing import PassOutputArgs


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    node = subgraph[0]
    domain = params.get_domain(node.op_type)

    if "lm_head" in node.name and params.get_bool_attr("skip_lm_head", False):
        return subgraph, [], None

    N = ryzenai_onnx_utils.matcher.get_attribute(node, "N")

    if params.get_int_attr("skip_small_n", 0) > N:
        return subgraph, [], None

    bits = ryzenai_onnx_utils.matcher.get_attribute(node, "bits", 4)
    if bits != 4:
        # we only support 4 bit NPU MatMulNBits
        return subgraph, [], None

    # input[4] is g_idx, which the custom op does not consume — select all other indices.
    new_node, cast_nodes, tvis = make_bf16_cast_wrapped_node(
        node,
        new_op_type="MatMulNBits",
        pass_id=pass_id,
        domain=domain,
        extractor=extractor,
        input_select=[0, 1, 2, 3, 5],
    )
    prune_config(node, new_node, params)

    return cast_nodes + [new_node], [], tvis


REPLACEMENT = replacement
PATTERN = ["MatMulNBits([?,?,?,?], ?)"]
