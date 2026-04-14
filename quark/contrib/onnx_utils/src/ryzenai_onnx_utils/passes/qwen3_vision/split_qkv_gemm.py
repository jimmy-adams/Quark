# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Split a fused QKV projection MatMul+Add into separate Q, K, V MatMul+Add nodes.

Matches the pattern (after ORT graph optimization):
    MatMul(input, qkv_weight)            -> [1, S, 3*H*D]
    Add(matmul_out, qkv_bias)            -> [1, S, 3*H*D]
    Reshape(add_out, shape)              -> [S, 3, H, D]
    Split(reshaped, axis=1)              -> 3x [S, 1, H, D]
    Squeeze(split_q), Squeeze(split_k), Squeeze(split_v)  -> 3x [S, H, D]

Replaces with:
    MatMul(input, q_weight) + Add(q_bias) -> Reshape -> [S, H, D]
    MatMul(input, k_weight) + Add(k_bias) -> Reshape -> [S, H, D]
    MatMul(input, v_weight) + Add(v_bias) -> Reshape -> [S, H, D]
"""

from __future__ import annotations

import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.transform.reshape import add_reshape
from ryzenai_onnx_utils.typing import PassOutputArgs, SubPass


def _is_supported(extractor: onnx.utils.Extractor, subgraph: list[onnx.NodeProto]) -> bool:
    """Validate that the matched QKV subgraph has initializer weights and axis-1 Split."""
    matmul, add, _reshape, split, _sq0, _sq1, _sq2 = subgraph

    # Weight and bias must be initializers
    if not ryzenai_onnx_utils.matcher.is_initializer(matmul.input[1], extractor):
        return False
    if not ryzenai_onnx_utils.matcher.is_initializer(add.input[1], extractor):
        return False

    # Weight last dim must be divisible by 3
    w_shape = ryzenai_onnx_utils.matcher.get_shape(matmul.input[1], extractor)
    if len(w_shape) != 2 or w_shape[1] % 3 != 0:
        return False

    # Split must be on axis 1 with 3 outputs
    axis = onnx.helper.get_node_attr_value(split, "axis")
    return axis == 1 and len(split.output) == 3


def replacement(
    extractor: onnx.utils.Extractor,
    _pass_id: str,
    subgraph: list[onnx.NodeProto],
    _params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    """Split fused QKV MatMul+Add into separate Q, K, V MatMul+Add+Reshape."""
    if not _is_supported(extractor, subgraph):
        return subgraph, [], None

    matmul, add, _reshape, _split, sq0, sq1, sq2 = subgraph

    input_name = matmul.input[0]
    w_name = matmul.input[1]
    b_name = add.input[1]

    w = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(w_name, extractor)
    b = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(b_name, extractor)

    # w is [K, 3*proj] (already transposed by gemm_to_matmul), split along axis 1
    proj_dim = w.shape[1] // 3
    dtype = ryzenai_onnx_utils.matcher.get_dtype(input_name, extractor)
    input_shape = ryzenai_onnx_utils.matcher.get_shape(input_name, extractor)
    squeeze_outputs = [sq0.output[0], sq1.output[0], sq2.output[0]]
    squeeze_shapes = [ryzenai_onnx_utils.matcher.get_shape(o, extractor) for o in squeeze_outputs]

    prefix = matmul.name
    nodes: list[onnx.NodeProto] = []
    new_tensors: list[onnx.TensorProto] = []
    tvis: list[onnx.ValueInfoProto] = []

    for i, (label, sq_out, sq_shape) in enumerate(zip(["q", "k", "v"], squeeze_outputs, squeeze_shapes, strict=False)):
        # Slice weight [K, 3*proj] -> [K, proj]
        w_slice = w[:, i * proj_dim : (i + 1) * proj_dim].copy()
        b_slice = b[i * proj_dim : (i + 1) * proj_dim].copy()

        w_tensor_name = f"{w_name}_{label}"
        b_tensor_name = f"{b_name}_{label}"

        w_tensor = onnx.numpy_helper.from_array(w_slice, name=w_tensor_name)
        b_tensor = onnx.numpy_helper.from_array(b_slice, name=b_tensor_name)
        new_tensors.extend([w_tensor, b_tensor])

        w_tvi = onnx.helper.make_tensor_value_info(w_tensor_name, dtype, list(w_slice.shape))
        b_tvi = onnx.helper.make_tensor_value_info(b_tensor_name, dtype, list(b_slice.shape))
        tvis.extend([w_tvi, b_tvi])

        # MatMul output: [1, S, proj_dim]
        matmul_out_name = f"{prefix}_{label}_matmul"
        matmul_out_shape = list(input_shape[:-1]) + [proj_dim]
        matmul_out_tvi = onnx.helper.make_tensor_value_info(matmul_out_name, dtype, matmul_out_shape)
        tvis.append(matmul_out_tvi)

        matmul_node = onnx.helper.make_node(
            "MatMul",
            inputs=[input_name, w_tensor_name],
            outputs=[matmul_out_name],
            name=f"{prefix}_{label}",
        )
        nodes.append(matmul_node)

        # Add bias
        add_out_name = f"{prefix}_{label}_add"
        add_out_tvi = onnx.helper.make_tensor_value_info(add_out_name, dtype, matmul_out_shape)
        tvis.append(add_out_tvi)

        add_node = onnx.helper.make_node(
            "Add",
            inputs=[matmul_out_name, b_tensor_name],
            outputs=[add_out_name],
            name=f"{prefix}_{label}_bias",
        )
        nodes.append(add_node)

        # Reshape [1, S, proj_dim] -> [S, H, D] (matching original Squeeze output shape)
        reshape_node, reshape_tvis, reshape_tensor = add_reshape(
            add_out_name,
            f"{prefix}_{label}_reshape_shape",
            sq_out,
            dtype,
            matmul_out_shape,
            sq_shape,
            name=f"{prefix}_{label}_reshape",
        )
        nodes.append(reshape_node)
        tvis.extend(reshape_tvis)
        new_tensors.append(reshape_tensor)

    return nodes, new_tensors, tvis


PATTERN = [
    SubPass(
        "QKV_MatMul_Add_Reshape_Split_Squeeze",
        [
            "MatMul([?,?], b0)",
            "Add([b0,?], b1)",
            "Reshape([b1,?], b2)",
            "Split([b2,?], [b3, b4, b5])",
            "Squeeze([b3,?], ?)",
            "Squeeze([b4,?], ?)",
            "Squeeze([b5,?], ?)",
        ],
    ),
]
REPLACEMENT = [replacement] * len(PATTERN)
