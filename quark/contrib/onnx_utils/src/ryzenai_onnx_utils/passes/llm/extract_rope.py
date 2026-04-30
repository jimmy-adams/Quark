# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
Normalization pass: extract rotary embeddings from GroupQueryAttention.

This is the inverse of llm.gqa. When a GQA node has do_rotary=1 (RoPE handled
internally), this pass creates explicit RotaryEmbedding nodes for Q and K and
sets do_rotary=0 on the GQA. This normalizes the graph so that downstream
prefill DD passes (dd/gqa_flatmha) can match the canonical
MatMulNBits → RotaryEmbedding → GQA pattern.
"""

import contextlib

import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.typing import PassOutputArgs


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    _params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    """Lift fused RoPE out of a GroupQueryAttention node.

    For a matched ``GroupQueryAttention`` whose ``do_rotary`` attribute is ``1``
    (i.e. RoPE is applied internally to the Q and K inputs), this pass:

    * inserts explicit ``RotaryEmbedding`` nodes for the Q and K inputs using the
      GQA's existing ``cos_cache`` / ``sin_cache`` and optional ``position_ids``;
    * rewires the GQA so its Q/K inputs come from those new ``RotaryEmbedding``
      outputs and its ``cos_cache`` / ``sin_cache`` / ``position_ids`` slots are
      cleared;
    * sets ``do_rotary=0`` on the GQA so the rotary stage stays out-of-line.

    The result is the canonical ``MatMulNBits -> RotaryEmbedding -> GQA`` shape
    that downstream prefill DD matchers (``dd/gqa_flatmha``) expect. This pass is
    a no-op for any GQA whose ``do_rotary`` is already ``0`` or whose
    ``cos_cache`` / ``sin_cache`` inputs are missing, so it is safe to register
    in pipelines that handle a mix of pre-rotated and rotary-fused models.

    Args:
        extractor: ONNX extractor used to resolve shapes and dtypes for the Q
            and K inputs (needed when emitting fresh ``value_info`` for the
            rotated tensors).
        pass_id: Unique pass identifier; used to suffix the names of the
            inserted nodes/tensors so they remain unique across repeated
            invocations.
        subgraph: Pattern-matched subgraph (a single ``GroupQueryAttention``
            node).
        _params: Standard ``ReplaceParams`` slot required by the
            ``PassFunction`` contract; unused by this pass.

    Returns:
        ``PassOutputArgs`` describing the new nodes (two ``RotaryEmbedding``
        nodes plus the rewritten ``GroupQueryAttention``), no new initializers,
        and ``ValueInfoProto`` entries for the rotated Q and K tensors.
    """
    gqa = subgraph[0]

    do_rotary = 0
    with contextlib.suppress(ValueError):
        do_rotary = onnx.helper.get_node_attr_value(gqa, "do_rotary")
    if do_rotary != 1:
        return subgraph, [], None

    if len(gqa.input) < 9 or not gqa.input[7] or not gqa.input[8]:
        return subgraph, [], None

    q_input = gqa.input[0]
    k_input = gqa.input[1]
    cos_cache = gqa.input[7]
    sin_cache = gqa.input[8]
    pos_ids = gqa.input[9] if len(gqa.input) > 9 and gqa.input[9] else ""

    num_heads = onnx.helper.get_node_attr_value(gqa, "num_heads")
    kv_num_heads = onnx.helper.get_node_attr_value(gqa, "kv_num_heads")

    rotary_interleaved = 0
    with contextlib.suppress(ValueError):
        rotary_interleaved = onnx.helper.get_node_attr_value(gqa, "rotary_interleaved")

    q_rotated = f"{q_input}_rotated_{pass_id}"
    k_rotated = f"{k_input}_rotated_{pass_id}"

    q_rope = onnx.helper.make_node(
        "RotaryEmbedding",
        inputs=[q_input, pos_ids, cos_cache, sin_cache],
        outputs=[q_rotated],
        name=f"q_rotary_{pass_id}",
        domain="com.microsoft",
        interleaved=rotary_interleaved,
        num_heads=num_heads,
    )

    k_rope = onnx.helper.make_node(
        "RotaryEmbedding",
        inputs=[k_input, pos_ids, cos_cache, sin_cache],
        outputs=[k_rotated],
        name=f"k_rotary_{pass_id}",
        domain="com.microsoft",
        interleaved=rotary_interleaved,
        num_heads=kv_num_heads,
    )

    rotary_embedding_dim = 0
    with contextlib.suppress(ValueError):
        rotary_embedding_dim = onnx.helper.get_node_attr_value(gqa, "rotary_embedding_dim")
    if rotary_embedding_dim != 0:
        ryzenai_onnx_utils.matcher.add_attribute(q_rope, "rotary_embedding_dim", rotary_embedding_dim)
        ryzenai_onnx_utils.matcher.add_attribute(k_rope, "rotary_embedding_dim", rotary_embedding_dim)

    new_inputs = list(gqa.input)
    new_inputs[0] = q_rotated
    new_inputs[1] = k_rotated
    new_inputs[7] = ""
    new_inputs[8] = ""
    if len(new_inputs) > 9:
        new_inputs[9] = ""

    new_gqa = onnx.helper.make_node(
        "GroupQueryAttention",
        inputs=new_inputs,
        outputs=gqa.output,
        name=gqa.name,
        domain=gqa.domain,
    )
    ryzenai_onnx_utils.matcher.copy_attributes(gqa, new_gqa)
    ryzenai_onnx_utils.matcher.set_attribute(new_gqa, "do_rotary", 0)

    new_nodes = [q_rope, k_rope, new_gqa]
    new_tvis = []

    q_shape = ryzenai_onnx_utils.matcher.get_shape(q_input, extractor)
    q_dtype = ryzenai_onnx_utils.matcher.get_dtype(q_input, extractor)
    new_tvis.append(onnx.helper.make_tensor_value_info(q_rotated, q_dtype, q_shape))

    k_shape = ryzenai_onnx_utils.matcher.get_shape(k_input, extractor)
    k_dtype = ryzenai_onnx_utils.matcher.get_dtype(k_input, extractor)
    new_tvis.append(onnx.helper.make_tensor_value_info(k_rotated, k_dtype, k_shape))

    return new_nodes, [], new_tvis


PATTERN = ["GroupQueryAttention([?,?,?,?,?,?,?,?,?], [?,?,?])"]
REPLACEMENT = replacement
