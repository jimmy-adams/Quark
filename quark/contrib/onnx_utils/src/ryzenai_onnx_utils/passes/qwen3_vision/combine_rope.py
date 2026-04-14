# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Replace the decomposed RoPE pattern with a single VRope node.

After fuse_rope, each Q/K RoPE path looks like:

    Reshape([linear_add, shape], x)        # [1,NP,1024] -> [NP,16,64]
    Split(x, [lo, hi])
    Neg(hi, neg_hi)
    Concat([neg_hi, lo], rot)
    Mul([x, cos], x_cos)
    Mul([rot, sin], rot_sin)
    Add([x_cos, rot_sin], rope_out)
    Transpose(rope_out, transposed)        # [NP,16,64] -> [16,NP,64]
    ---- pattern boundary ----
    Transpose(transposed, restored)        # [16,NP,64] -> [NP,16,64]
    Unsqueeze(restored, unsq)              # [1,NP,16,64]
    Reshape(unsq, mha_in)                  # [1,NP,1024]

This pass collapses the 7 RoPE compute nodes (Reshape through Add) plus
the first Transpose into a single VRope node whose output is
``[num_heads, seq, head_dim]`` = ``[16, NP, 64]``.

The second Transpose, Unsqueeze, and final Reshape are NOT part of the
pattern — they stay in the graph as-is and are consumed by the MHA
partition passes (``sd15/mha_to_sd_mha`` and ``remove_sdmha_transpose_chain``).

48 matches expected (24 layers x Q + K).
"""

from __future__ import annotations

import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.matcher import add_attribute, get_dtype, get_shape
from ryzenai_onnx_utils.transform.cast import (
    add_cast_bfloat16_to_dtype,
    add_cast_dtype_to_bfloat16,
)
from ryzenai_onnx_utils.typing import PassOutputArgs


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    """Replace the decomposed RoPE pattern + Transpose with a single VRope node."""
    domain = params.get_domain("VRope")

    reshape_in = subgraph[0]
    mul_cos = subgraph[4]
    mul_sin = subgraph[5]
    t_heads_first = subgraph[7]

    linear_add = reshape_in.input[0]
    cos_input = mul_cos.input[1]
    sin_input = mul_sin.input[1]
    vrope_output = t_heads_first.output[0]

    linear_add_shape = list(get_shape(linear_add, extractor))  # [1, NP, 1024]
    input_shape = list(get_shape(reshape_in.output[0], extractor))  # [NP, 16, 64]
    cos_shape = list(get_shape(cos_input, extractor))  # [NP, 1, 64]
    sin_shape = list(get_shape(sin_input, extractor))  # [NP, 1, 64]
    output_shape = list(get_shape(vrope_output, extractor))  # [16, NP, 64]

    new_nodes: list[onnx.NodeProto] = []
    tvis: list[onnx.ValueInfoProto] = []

    # Pre-cast all inputs to bfloat16
    vrope_inputs: list[str] = []
    for name, shape in [(linear_add, linear_add_shape), (cos_input, cos_shape), (sin_input, sin_shape)]:
        cast_out = f"{name}_vrope_pre_{pass_id}"
        cast_nodes, cast_tvis = add_cast_dtype_to_bfloat16(
            name,
            cast_out,
            shape,
            domain,
            get_dtype(name, extractor),
        )
        new_nodes.extend(cast_nodes)
        tvis.extend(cast_tvis)
        vrope_inputs.append(cast_out)

    # VRope: all inputs bfloat16, output bfloat16
    vrope_bf16_out = f"vrope_bf16_{pass_id}"
    vrope = onnx.helper.make_node(
        "VRope",
        inputs=vrope_inputs,
        outputs=[vrope_bf16_out],
        name=f"vrope_{pass_id}",
        domain=domain,
    )
    add_attribute(vrope, "input_shape", input_shape)
    add_attribute(vrope, "cos_shape", cos_shape)
    add_attribute(vrope, "output_shape", output_shape)
    add_attribute(vrope, "in_dtypes", ["bfloat16", "bfloat16", "bfloat16"])
    add_attribute(vrope, "out_dtypes", ["bfloat16"])

    add_attribute(vrope, "offload_npu", 1)
    add_attribute(vrope, "enable_ctrl_pkt", True)
    add_attribute(vrope, "transpose", "output")

    new_nodes.append(vrope)

    # Post-cast bfloat16 back to original dtype
    post_cast, post_cast_tvi = add_cast_bfloat16_to_dtype(
        vrope_bf16_out,
        vrope_output,
        output_shape,
        domain,
        get_dtype(linear_add, extractor),
    )
    new_nodes.extend(post_cast)
    tvis.extend(post_cast_tvi)

    return new_nodes, [], tvis


PATTERN = [
    "Reshape([?, ?], x)",
    "Split([x, ?], [lo, hi])",
    "Neg([hi], neg_hi)",
    "Concat([neg_hi, lo], rot)",
    "Mul([x, ?], x_cos)",
    "Mul([rot, ?], rot_sin)",
    "Add([x_cos, rot_sin], rope_out)",
    "Transpose([rope_out], transposed)",
]
REPLACEMENT = replacement
