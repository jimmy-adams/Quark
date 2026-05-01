# Copyright (C) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass replaces GQA + MatMulNBits subgraphs with a single GQO custom op.
"""

import logging

import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.transform.cast import add_post_casts_from_bf16, add_pre_casts_to_bf16
from ryzenai_onnx_utils.typing import PassOutputArgs, SubPass

_logger = logging.getLogger(__name__)


def _all_matmulnbits_are_int4(subgraph: list[onnx.NodeProto], pass_id: str) -> bool:
    """
    Return True iff every MatMulNBits node in the matched subgraph has bits=4.

    The RyzenAI EP / DD `mladfmatmulbias` kernel only supports 4-bit weights.
    Mixed-bit models (e.g. KLD-calibrated INT4/INT8 builds such as
    `Qwen3-8B-ONNX/.../cpu-int4-kld-block-128`) include `MatMulNBits` nodes with
    `bits=8`. Fusing such nodes into a `com.ryzenai::GQO` op and then trying to
    pack the 8-bit weights with the 4-bit packer used to either emit a
    misleading "K/N dims not supported" warning (because the K computation in
    `preprocess_matmulnbits_packed_weights` doubled the real K) or, in the
    SSMLP/GQO add-npu-weights pass, segfault inside the C++ packer.
    Reject the match early so the original ONNX-spec ops survive.
    """
    for node in subgraph:
        if node.op_type != "MatMulNBits":
            continue
        bits = ryzenai_onnx_utils.matcher.get_attribute(node, "bits", 4)
        if bits != 4:
            _logger.warning(
                f"GQO pass {pass_id}: skipping fusion because MatMulNBits node "
                f"{node.name!r} has unsupported bits={bits}; only bits=4 is supported "
                "by the RyzenAI EP. The matched subgraph will be left unchanged."
            )
            return False
    return True


def add_casts(
    before_cast_inputs: list[str],
    before_cast_outputs: list[str],
    pass_id: str,
    domain: str,
    extractor: onnx.utils.Extractor,
    cast_kv_cache: bool,
) -> tuple[list[onnx.NodeProto], list[onnx.ValueInfoProto], list[str], list[str]]:
    new_nodes = []
    new_tvis = []

    eager_hybrid = True
    new_pre_casts, new_pre_cast_tvis = add_pre_casts_to_bf16(
        before_cast_inputs[:3], pass_id, domain, extractor, eager_hybrid
    )
    new_nodes.extend(new_pre_casts)
    new_tvis.extend(new_pre_cast_tvis)
    new_inputs = [new_pre_casts[0].output[0]]
    if before_cast_inputs[1] != "":
        new_inputs.extend([new_pre_casts[1].output[0], new_pre_casts[2].output[0]])
    else:
        new_inputs.extend([*before_cast_inputs[1:3]])

    if cast_kv_cache:
        new_post_casts, new_post_cast_tvis = add_post_casts_from_bf16(
            before_cast_outputs[:2], pass_id, domain, extractor, eager_hybrid
        )
        new_nodes.extend(new_post_casts)
        new_tvis.extend(new_post_cast_tvis)
    new_post_cast, new_post_tvi = add_post_casts_from_bf16(
        [before_cast_outputs[2]], pass_id, domain, extractor, eager_hybrid
    )
    new_nodes.extend(new_post_cast)
    new_tvis.extend(new_post_tvi)

    new_inputs.extend([*before_cast_inputs[3:]])

    if cast_kv_cache:
        new_outputs = [
            new_post_casts[0].input[0],
            new_post_casts[1].input[0],
            new_post_cast[0].input[0],
        ]
    else:
        new_outputs = [
            *before_cast_outputs[:2],
            new_post_cast[0].input[0],
        ]
    return new_nodes, new_tvis, new_inputs, new_outputs


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    domain = params.get_domain("GQO")
    gqa = subgraph[-2]
    matmul = subgraph[-1]

    if not _all_matmulnbits_are_int4(subgraph, pass_id):
        return subgraph, [], []

    assert len(gqa.input) == 12, f"Got {len(gqa.input)} expected 12 inputs for GQA"
    assert len(matmul.input) == 6, f"Got {len(matmul.input)} expected 6 inputs for following matmul"

    if gqa.input[10]:
        _logger.warning(
            f"GQA node {gqa.name} has non-empty attention_bias which is not supported for eager GQO. AIE GQA must be disabled with hybrid_dbg_use_aie_gqa=0"
        )

    separate_qkv = gqa.input[1] != "" and gqa.input[2] != ""
    if separate_qkv and len(subgraph) == 3:
        # only use the last pattern if using separate q, k, v inputs
        return subgraph, [], []

    if separate_qkv:
        key_name = gqa.input[1]
        value_name = gqa.input[2]
    else:
        # use placeholders assuming concatenated qkv input
        key_name = ""
        value_name = ""

    before_cast_inputs = [
        gqa.input[0],
        key_name,
        value_name,
        *gqa.input[3:],
        # matmul initializer
        *matmul.input[1:4],
        # skip empty group tensor index
        matmul.input[5],
    ]

    before_cast_outputs = [
        *gqa.output[1:],
        matmul.output[0],
    ]

    cast_kv_cache = params.get_bool_attr("cast_kv_cache", True)
    new_nodes, new_tvis, new_inputs, new_outputs = add_casts(
        before_cast_inputs,
        before_cast_outputs,
        pass_id,
        domain,
        extractor,
        cast_kv_cache,
    )

    new_node = onnx.helper.make_node(
        "GQO",
        inputs=new_inputs,
        outputs=new_outputs,
        name=f"gqo_{pass_id}",
        domain=domain,
    )
    ryzenai_onnx_utils.matcher.copy_attributes(gqa, new_node)

    rotary_embedding_dim = ryzenai_onnx_utils.matcher.get_attribute(new_node, "rotary_embedding_dim", 0)
    do_rotary = ryzenai_onnx_utils.matcher.get_attribute(new_node, "do_rotary", 0) != 0

    # remove rotary_embedding_dim attr if no rotation is needed
    if ryzenai_onnx_utils.matcher.has_attribute(new_node, "rotary_embedding_dim") and not do_rotary:
        ryzenai_onnx_utils.matcher.delete_attribute(new_node, "rotary_embedding_dim")

    # this also checks if attribute is missing in the first place
    if rotary_embedding_dim == 0 and do_rotary:
        COS_CACHE_INPUT_IDX = 7
        cos_cache_dims = ryzenai_onnx_utils.matcher.get_shape(new_node.input[COS_CACHE_INPUT_IDX], extractor)
        if isinstance(cos_cache_dims[-1], int) and cos_cache_dims[-1] > 0:
            ryzenai_onnx_utils.matcher.set_attribute(new_node, "rotary_embedding_dim", cos_cache_dims[-1] * 2)

    for attr in matmul.attribute:
        attr.name = f"o_proj_{attr.name}"
    ryzenai_onnx_utils.matcher.copy_attributes(matmul, new_node)

    if new_inputs[9]:
        ryzenai_onnx_utils.matcher.add_attribute(new_node, "dyn_pos_ids", 1)

    head_size = ryzenai_onnx_utils.matcher.get_shape(new_node.input[3], extractor)[-1]
    if not separate_qkv:
        qkv_input_tvi = [x for x in new_tvis if x.name == new_node.input[0]][0]
        qkv_input_dim = ryzenai_onnx_utils.matcher.get_shape(qkv_input_tvi)[-1]
        kv_num_heads = onnx.helper.get_node_attr_value(new_node, "kv_num_heads")
        num_heads = onnx.helper.get_node_attr_value(new_node, "num_heads")
        assert head_size == qkv_input_dim / (num_heads + 2 * kv_num_heads)

    ryzenai_onnx_utils.matcher.add_attribute(new_node, "head_size", head_size)

    new_nodes.append(new_node)

    # Enumerate every shape subgraph[0] can take across the three PATTERN
    # entries (at the bottom of this file) and decide whether the node
    # needs to survive alongside the new GQO.
    if subgraph[0].op_type == "MatMulNBits":
        # GQO_Pre_Merged_QKV: subgraph[0] is the preceding QKV MatMulNBits
        # whose output feeds GQO's packed-QKV input slot. It MUST stay.
        # Rename defensively in case the base model already had a fused
        # qkv matmul with the same default name.
        subgraph[0].name = f"MatMulNBits_{pass_id}"
        new_nodes.append(subgraph[0])
    elif subgraph[0].op_type == "Concat" and not separate_qkv:
        # GQO_Pre_Split_QKV (separate_qkv=False branch): subgraph[0] is a
        # Concat that packs three upstream Q/K/V tensors into the packed-QKV
        # tensor GQO consumes. Keep the Concat so that wire survives. The
        # separate_qkv=True branch of pattern 2 early-returned at the top
        # of this function and never reaches here.
        new_nodes.append(subgraph[0])
    elif subgraph[0].op_type == "GroupQueryAttention":
        # GQO_unsplit_QKV: subgraph[0] IS the GQA that the new com.ryzenai::GQO
        # just replaced. Appending it back leaves two nodes both writing
        # present_key / present_value, which fails ONNX Runtime's load-time
        # uniqueness check ("Duplicate definition of name"). Drop it.
        pass

    return new_nodes, [], new_tvis


PATTERN = [
    SubPass(
        "GQO_Pre_Merged_QKV",
        [
            "MatMulNBits([?,?,?,?,?,?], [a1])",
            "GroupQueryAttention([a1,?,?,?,?,?,?,?,?], [a0,?,?])",
            "MatMulNBits([a0,?,?,?,?,?], [?])",
        ],
    ),
    SubPass(
        "GQO_Pre_Split_QKV",
        [
            "Concat([?,?,?], [a1])",
            "GroupQueryAttention([a1,?,?,?,?,?,?,?,?], [a0,?,?])",
            "MatMulNBits([a0,?,?,?,?,?], [?])",
        ],
    ),
    SubPass(
        "GQO_unsplit_QKV",
        [
            "GroupQueryAttention([?,?,?,?,?,?,?,?,?], [a0,?,?])",
            "MatMulNBits([a0,?,?,?,?,?], [?])",
        ],
    ),
]
REPLACEMENT = replacement
