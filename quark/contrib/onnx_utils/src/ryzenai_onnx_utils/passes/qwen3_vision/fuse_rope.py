# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Insert Transpose pairs for Q/K RoPE outputs and V inputs of MHA.

Each MHA layer's Q and K paths contain a RoPE computation that outputs
``[seq, num_heads, head_dim]``.  The NPU kernel expects
``[num_heads, seq, head_dim]``.  This pass inserts a Transpose pair
(perm=[1,0,2]) after every RoPE Add so that the layout boundary is
explicitly marked in the graph.

For V, the NPU uses a GemmTranspose that also outputs in
``[num_heads, seq, head_dim]`` layout.  This pass decomposes the V path
from ``[1, NP, 1024]`` into ``[NP, 16, 64]``, inserts the same Transpose
pair, and reshapes back to ``[1, NP, 1024]`` for MHA.

Implemented as two pattern subpasses:
  1. Q/K RoPE pattern (48 matches = 24 layers x Q + K)
  2. V MHA pattern (24 matches = 24 layers)
"""

from __future__ import annotations

import logging

import numpy as np
import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.matcher import get_dtype, get_shape
from ryzenai_onnx_utils.typing import PassOutputArgs

_logger = logging.getLogger(__name__)

_NUM_HEADS = 16
_HEAD_DIM = 64


# ---------------------------------------------------------------------------
# Subpass 1: Q/K RoPE Transpose insertion
# ---------------------------------------------------------------------------


def _replacement_qk(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    """Insert a Transpose pair after the RoPE Add for Q/K heads-first layout."""
    add_node = subgraph[6]  # the RoPE Add
    rope_out = add_node.output[0]

    shape = list(get_shape(rope_out, extractor))
    dtype = get_dtype(rope_out, extractor)
    transposed_shape = [shape[1], shape[0], shape[2]]

    t1_out = f"{rope_out}_rope_heads_first_{pass_id}"
    t2_out = f"{rope_out}_rope_seq_first_{pass_id}"

    t1 = onnx.helper.make_node(
        "Transpose",
        inputs=[rope_out],
        outputs=[t1_out],
        name=f"rope_transpose_to_heads_first_{pass_id}",
        perm=[1, 0, 2],
    )
    t1_tvi = onnx.helper.make_tensor_value_info(t1_out, dtype, transposed_shape)

    t2 = onnx.helper.make_node(
        "Transpose",
        inputs=[t1_out],
        outputs=[t2_out],
        name=f"rope_transpose_to_seq_first_{pass_id}",
        perm=[1, 0, 2],
    )
    t2_tvi = onnx.helper.make_tensor_value_info(t2_out, dtype, shape)

    # Rewire all consumers of rope_out (outside the matched subgraph) to t2_out.
    # The replacement function runs before replace_subgraph removes the
    # original nodes, so the matched nodes are still in graph.node — skip them.
    subgraph_outputs = {o for n in subgraph for o in n.output}
    for node in extractor.graph.node:
        if any(o in subgraph_outputs for o in node.output):
            continue
        for i, inp in enumerate(node.input):
            if inp == rope_out:
                node.input[i] = t2_out

    # Also rewire graph outputs if any reference rope_out
    for graph_out in extractor.graph.output:
        if graph_out.name == rope_out:
            graph_out.name = t2_out

    return subgraph + [t1, t2], [], [t1_tvi, t2_tvi]


# ---------------------------------------------------------------------------
# Subpass 2: V Transpose chain for MHA
# ---------------------------------------------------------------------------


def _replacement_v(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    """Insert Reshape+Transpose pair on the V input of MHA for heads-first layout."""
    (mha,) = subgraph

    v_input = mha.input[2]  # V input: [1, NP, 1024]
    v_dtype = get_dtype(v_input, extractor)
    v_shape = list(get_shape(v_input, extractor))  # [1, NP, 1024]
    seq_dim = v_shape[1]  # "num_patches" or int

    new_initializers: list[onnx.TensorProto] = []

    # Shared shape constants — reuse if already in wmap
    shape_to_3d_name = "fuse_rope_shape_to_3d"
    if shape_to_3d_name not in extractor.wmap:
        new_initializers.append(
            onnx.numpy_helper.from_array(np.array([-1, _NUM_HEADS, _HEAD_DIM], dtype=np.int64), name=shape_to_3d_name)
        )

    shape_to_mha_name = "fuse_rope_shape_to_mha"
    if shape_to_mha_name not in extractor.wmap:
        new_initializers.append(
            onnx.numpy_helper.from_array(
                np.array([1, -1, _NUM_HEADS * _HEAD_DIM], dtype=np.int64), name=shape_to_mha_name
            )
        )

    unsq_axes_name = "fuse_rope_unsq_axes"
    if unsq_axes_name not in extractor.wmap:
        new_initializers.append(onnx.numpy_helper.from_array(np.array([0], dtype=np.int64), name=unsq_axes_name))

    # Step 1: Reshape [1, NP, 1024] -> [NP, 16, 64]
    r1_out = f"{v_input}_v_to_3d_{pass_id}"
    r1 = onnx.helper.make_node(
        "Reshape",
        inputs=[v_input, shape_to_3d_name],
        outputs=[r1_out],
        name=f"v_reshape_to_3d_{pass_id}",
    )
    r1_tvi = onnx.helper.make_tensor_value_info(r1_out, v_dtype, [seq_dim, _NUM_HEADS, _HEAD_DIM])

    # Step 2: Transpose pair [NP, 16, 64] -> [16, NP, 64] -> [NP, 16, 64]
    t1_out = f"{v_input}_v_heads_first_{pass_id}"
    t2_out = f"{v_input}_v_seq_first_{pass_id}"

    t1 = onnx.helper.make_node(
        "Transpose",
        inputs=[r1_out],
        outputs=[t1_out],
        name=f"v_transpose_to_heads_first_{pass_id}",
        perm=[1, 0, 2],
    )
    t1_tvi = onnx.helper.make_tensor_value_info(t1_out, v_dtype, [_NUM_HEADS, seq_dim, _HEAD_DIM])

    t2 = onnx.helper.make_node(
        "Transpose",
        inputs=[t1_out],
        outputs=[t2_out],
        name=f"v_transpose_to_seq_first_{pass_id}",
        perm=[1, 0, 2],
    )
    t2_tvi = onnx.helper.make_tensor_value_info(t2_out, v_dtype, [seq_dim, _NUM_HEADS, _HEAD_DIM])

    # Step 3: Unsqueeze [NP, 16, 64] -> [1, NP, 16, 64]
    unsq_out = f"{v_input}_v_unsqueeze_{pass_id}"
    unsq = onnx.helper.make_node(
        "Unsqueeze",
        inputs=[t2_out, unsq_axes_name],
        outputs=[unsq_out],
        name=f"v_unsqueeze_{pass_id}",
    )
    unsq_tvi = onnx.helper.make_tensor_value_info(unsq_out, v_dtype, [1, seq_dim, _NUM_HEADS, _HEAD_DIM])

    # Step 4: Reshape [1, NP, 16, 64] -> [1, NP, 1024]
    r2_out = f"{v_input}_v_to_mha_{pass_id}"
    r2 = onnx.helper.make_node(
        "Reshape",
        inputs=[unsq_out, shape_to_mha_name],
        outputs=[r2_out],
        name=f"v_reshape_to_mha_{pass_id}",
    )
    r2_tvi = onnx.helper.make_tensor_value_info(r2_out, v_dtype, v_shape)

    # Rewire MHA V input
    mha.input[2] = r2_out

    return (
        [r1, t1, t2, unsq, r2, mha],
        new_initializers,
        [r1_tvi, t1_tvi, t2_tvi, unsq_tvi, r2_tvi],
    )


# ---------------------------------------------------------------------------
# Pass registration — two subpasses
# ---------------------------------------------------------------------------

_PATTERN_QK = [
    "Reshape([?, ?], x)",
    "Split([x, ?], [lo, hi])",
    "Neg([hi], neg_hi)",
    "Concat([neg_hi, lo], rot)",
    "Mul([x, ?], x_cos)",
    "Mul([rot, ?], rot_sin)",
    "Add([x_cos, rot_sin], rope_out)",
]

_PATTERN_V = ["MultiHeadAttention([?,?,?], ?)"]

PATTERN = [_PATTERN_QK, _PATTERN_V]
REPLACEMENT = [_replacement_qk, _replacement_v]
