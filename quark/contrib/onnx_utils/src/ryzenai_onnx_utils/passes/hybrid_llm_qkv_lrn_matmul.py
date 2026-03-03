# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass adds a Concat node to concatenate the outputs of q, k, v MatMulNBits
that have a per-head normalization before a GroupQueryAttention node so it's
passed as a single packed QKV input.
"""

import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.typing import PassOutputArgs


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    npu_only = params.get_bool_attr("npu_only", False)
    if npu_only:
        return subgraph, [], None

    q_matmul = subgraph[0]
    k_matmul = subgraph[1]
    v_matmul = subgraph[2]
    q_norm = subgraph[3]
    k_norm = subgraph[4]
    gqa = subgraph[5]

    # assuming matmulnbits have weights, scales, zero points and bias
    assert len(q_matmul.input) == len(k_matmul.input) == len(v_matmul.input)
    assert len(q_matmul.input) == 6
    assert q_matmul.input[0] == k_matmul.input[0] == v_matmul.input[0]

    new_nodes = []
    new_tvis = []

    qkv_output_name = v_matmul.output[0].replace("v_proj", "qkv_proj")

    q_norm_shape = ryzenai_onnx_utils.matcher.get_shape(q_norm.output[0], extractor)
    k_norm_shape = ryzenai_onnx_utils.matcher.get_shape(k_norm.output[0], extractor)
    v_matmul_shape = ryzenai_onnx_utils.matcher.get_shape(v_matmul.output[0], extractor)
    assert (
        isinstance(q_norm_shape[-1], int) and isinstance(k_norm_shape[-1], int) and isinstance(v_matmul_shape[-1], int)
    )
    concat_shape = list(q_norm_shape)[:-1] + [q_norm_shape[-1] + k_norm_shape[-1] + v_matmul_shape[-1]]

    # Create Concat node
    concat_node = onnx.helper.make_node(
        "Concat",
        inputs=[q_norm.output[0], k_norm.output[0], v_matmul.output[0]],
        outputs=[qkv_output_name],
        axis=2,  # Concatenate along feature dimension (last axis)
    )

    # Create tensor value info for the output
    concat_tvi = onnx.helper.make_tensor_value_info(
        qkv_output_name,
        ryzenai_onnx_utils.matcher.get_dtype(v_matmul.output[0], extractor),
        concat_shape,
    )

    q_matmul.name = f"MatMulNBits_q_{pass_id}"
    k_matmul.name = f"MatMulNBits_k_{pass_id}"
    v_matmul.name = f"MatMulNBits_v_{pass_id}"

    gqa.input[0] = qkv_output_name
    gqa.input[1] = ""  # empty key input
    gqa.input[2] = ""  # empty value input

    new_nodes.extend(subgraph)
    new_nodes.append(concat_node)
    new_tvis.append(concat_tvi)

    return new_nodes, [], new_tvis


PATTERN = [
    "MatMulNBits([?,?,?,?,?],a1)",
    "MatMulNBits([?,?,?,?,?],a2)",
    "MatMulNBits([?,?,?,?,?],a3)",
    "SimplifiedLayerNormalization([a1,?],a4)",
    "SimplifiedLayerNormalization([a2,?],a5)",
    "GroupQueryAttention([a4,a5,a3,?,?,?,?,?,?],[?,?,?])",
]
REPLACEMENT = replacement
