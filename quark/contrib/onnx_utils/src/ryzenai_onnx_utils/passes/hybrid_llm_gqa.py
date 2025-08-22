# Copyright (c) 2024 Advanced Micro Devices, Inc.

import contextlib

import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.typing import PassOutputArgs


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    q_rotary = subgraph[0]
    k_rotary = subgraph[1]
    v_matmul = subgraph[2]
    gqa = subgraph[3]

    new_nodes = [v_matmul]

    new_inputs = [
        q_rotary.input[0],  # q_matmul
        k_rotary.input[0],  # k_matmul
        v_matmul.output[0],  # v_matmul
        *gqa.input[3:7],
        *q_rotary.input[2:4],
    ]

    new_gqa = onnx.helper.make_node(
        "GroupQueryAttention",
        inputs=new_inputs,
        outputs=gqa.output,
        name=gqa.name,
        domain=gqa.domain,
    )
    ryzenai_onnx_utils.matcher.copy_attributes(gqa, new_gqa)
    ryzenai_onnx_utils.matcher.set_attribute(new_gqa, "do_rotary", 1)
    with contextlib.suppress(ValueError):
        rotary_embedding_dim = onnx.helper.get_node_attr_value(q_rotary, "rotary_embedding_dim")
        ryzenai_onnx_utils.matcher.add_attribute(new_gqa, "rotary_embedding_dim", rotary_embedding_dim)
    new_nodes.append(new_gqa)

    return new_nodes, [], []


PATTERN = [
    "RotaryEmbedding([?,?,?,?], a0)",
    "RotaryEmbedding([?,?,?,?], a1)",
    "MatMulNBits([?,?,?,?,?], [a2])",  # v
    "GroupQueryAttention([a0,a1,a2,?,?,?,?,?,?], [?,?,?])",
]
REPLACEMENT = replacement
