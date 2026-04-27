# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass replaces the q, k, v MatMulNBits and GQA pattern with a DD FlatMHA
operator for DD fusion. It can optionally fuse the qk matmulnbits into one as
well or keep them separate depending on the inputs of FLATMHA.
"""

import logging
from collections.abc import Sequence

import numpy as np
import onnx

import ryzenai_onnx_utils.matcher
import ryzenai_onnx_utils.transform
import ryzenai_onnx_utils.transform.reshape
from ryzenai_onnx_utils.transform import hybrid_llm
from ryzenai_onnx_utils.transform.cast import (
    add_cast_bfloat16_to_dtype_auto,
    add_cast_dtype_to_bfloat16_auto,
)
from ryzenai_onnx_utils.typing import PassOutputArgs, ShapeType, SubPass

_logger = logging.getLogger(__name__)


def concatenate_initializers(
    q_matmul: onnx.NodeProto, k_matmul: onnx.NodeProto, index: int, extractor: onnx.utils.Extractor
) -> tuple[onnx.TensorProto, onnx.ValueInfoProto]:
    q_np = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(q_matmul.input[index], extractor)
    k_np = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(k_matmul.input[index], extractor)

    qk_np = np.concatenate((q_np, k_np), 0)
    qk_np_name: str = q_matmul.input[index].replace("q_proj", "qk_proj")
    qk_np_name = qk_np_name.replace("Add", "MatMulNBits")
    qk_tensor = onnx.numpy_helper.from_array(qk_np, qk_np_name)
    tvi = onnx.helper.make_tensor_value_info(qk_np_name, onnx.helper.np_dtype_to_tensor_dtype(qk_np.dtype), qk_np.shape)
    return qk_tensor, tvi


def get_qk_attribute(matmuls: Sequence[onnx.NodeProto], attr_name: str, check_equal: bool) -> onnx.AttributeProto:
    """
    Go through the qk matmuls and extract the attribute values. Check if they're
    equal, except for the case of N where we add them together

    Args:
        matmuls (Sequence[NodeProto]): q, k matmuls
        attr_name (str): Name of the attribute to get
        check_equal (bool): Check if attribute value across matmuls are equal
    """
    attr_value = None
    for matmul in matmuls:
        if attr_value is None:
            attr_value = onnx.helper.get_node_attr_value(matmul, attr_name)
        else:
            new_value = onnx.helper.get_node_attr_value(matmul, attr_name)
            if check_equal:
                assert attr_value == new_value
            else:
                # for N
                attr_value += new_value
    return onnx.helper.make_attribute(attr_name, attr_value)


def replace_output_shape(graph: onnx.GraphProto, output_name: str, dtype: int, new_shape: ShapeType) -> None:
    index = next(i for i, v in enumerate(graph.output) if v.name == output_name)
    graph.output.pop(index)
    new_tvi = onnx.helper.make_tensor_value_info(output_name, dtype, new_shape)
    graph.output.insert(index, new_tvi)


def create_sin_cos_cache(
    extractor: onnx.utils.Extractor, sin_name: str, cos_name: str, params: ryzenai_onnx_utils.ReplaceParams
) -> tuple[list[onnx.NodeProto], list[onnx.ValueInfoProto]]:
    new_nodes = []
    new_tvis = []
    # gemma3-4B-text has no rope cache named "sin_cache_local" and "cos_cache_local"
    sin_cache = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(sin_name, extractor)
    sin_cache_unsqueeze = np.expand_dims(sin_cache, axis=1)
    cos_cache = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(cos_name, extractor)
    cos_cache_unsqueeze = np.expand_dims(cos_cache, axis=1)
    cache_size = cos_cache.shape[1]
    head_size = cache_size
    tensor_name = sin_name + "_" + cos_name
    sin_cos_cache = np.concatenate((cos_cache_unsqueeze, sin_cache_unsqueeze), 1)

    # if sin_cos_cache.dtype != ml_dtypes.bfloat16:
    sin_cos_cache = sin_cos_cache.astype(np.float32)
    sin_cos_cache_tensor = onnx.helper.make_tensor(
        tensor_name,
        onnx.TensorProto.FLOAT,
        sin_cos_cache.shape,
        sin_cos_cache.tobytes(),
        True,
    )

    sin_cos_cache_node = onnx.helper.make_node(
        "Constant",
        inputs=[],
        outputs=[tensor_name],
        value=sin_cos_cache_tensor,
        name="sin_cos_cache" + tensor_name,
    )
    new_tvi = onnx.helper.make_tensor_value_info(
        tensor_name,
        onnx.TensorProto.FLOAT,
        sin_cos_cache.shape,
    )
    new_nodes.append(sin_cos_cache_node)
    new_tvis.append(new_tvi)

    ends_name = "input_ids_padded_shape"
    io_to_pad = hybrid_llm.get_input_ids_name(extractor.graph, params.attributes)
    dyn_input_name = f"{io_to_pad}_padded"
    dyn_input_shape = ryzenai_onnx_utils.matcher.get_shape(dyn_input_name, extractor)
    use_legacy_2d_shape = len(dyn_input_shape) == 2

    # Create constant nodes (0 and 1) for the Slice operation
    for const_val in (0, 1):
        const_node, const_tvi = ryzenai_onnx_utils.matcher.get_integer_const_by_value(const_val, extractor)
        if const_node is not None and const_tvi is not None:
            new_nodes.append(const_node)
            new_tvis.append(const_tvi)
    if use_legacy_2d_shape:
        shape_node = onnx.helper.make_node("Shape", inputs=[dyn_input_name], outputs=[ends_name], start=1)
        new_nodes.append(shape_node)
        new_tvis.append(
            onnx.helper.make_tensor_value_info(
                ends_name,
                onnx.TensorProto.INT64,
                (1,),
            )
        )
    else:
        full_shape_name = "input_ids_padded_shape_full"
        seq_len_scalar_name = "input_ids_padded_seq_len_scalar"
        # Build Slice.ends as a 1-element INT64 tensor from sequence_length_padded
        # so starts/ends keep matching shapes when dyn_input is not rank-2.
        shape_node = onnx.helper.make_node("Shape", inputs=[dyn_input_name], outputs=[full_shape_name])
        new_nodes.append(shape_node)
        new_tvis.append(
            onnx.helper.make_tensor_value_info(
                full_shape_name,
                onnx.TensorProto.INT64,
                None,
            )
        )
        gather_node = onnx.helper.make_node(
            "Gather",
            inputs=[full_shape_name, "const_1"],
            outputs=[seq_len_scalar_name],
            axis=0,
        )
        new_nodes.append(gather_node)
        new_tvis.append(
            onnx.helper.make_tensor_value_info(
                seq_len_scalar_name,
                onnx.TensorProto.INT64,
                (),
            )
        )
        reshape_ends_node = onnx.helper.make_node(
            "Reshape",
            inputs=[seq_len_scalar_name, "const_1"],
            outputs=[ends_name],
        )
        new_nodes.append(reshape_ends_node)
        new_tvis.append(
            onnx.helper.make_tensor_value_info(
                ends_name,
                onnx.TensorProto.INT64,
                (1,),
            )
        )
    slice_name = "sin_cos_cache_prefill_slice" + tensor_name
    slice_node_name = "sin_cos_cache_slice" + tensor_name
    sin_cos_cache_slice_node = onnx.helper.make_node(
        "Slice",
        inputs=[tensor_name, "const_0", "input_ids_padded_shape", "const_0", "const_1"],
        outputs=[slice_name],
        name=slice_node_name,
    )

    new_tvi_2 = onnx.helper.make_tensor_value_info(
        slice_name,
        onnx.TensorProto.FLOAT,
        ("sequence_length_padded", 2, head_size),
    )
    new_nodes.append(sin_cos_cache_slice_node)
    new_tvis.append(new_tvi_2)

    return new_nodes, new_tvis


def add_attention_mask() -> tuple[list[onnx.NodeProto], list[onnx.ValueInfoProto]]:
    new_nodes = []
    new_tvis = []

    attn_mask_node = onnx.helper.make_node(
        "Constant",
        inputs=[],
        outputs=["attention_mask_const"],
        value_ints=[1],
        name="attn_mask_node",
    )
    new_nodes.append(attn_mask_node)
    new_tvis.append(
        onnx.helper.make_tensor_value_info(
            "attention_mask_const",
            onnx.TensorProto.INT64,
            [1],
        )
    )

    cast_node = onnx.helper.make_node(
        "Cast",
        # before sub
        inputs=["/model/attn_mask_reformat/attn_mask_subgraph/ReduceSum/output_0"],
        # after sub
        # inputs=["/model/attn_mask_reformat/attn_mask_subgraph/Sub/output_0"],
        outputs=["attention_mask_casted"],
        name="attn_cast",
        to=onnx.TensorProto.UINT32,
    )
    new_nodes.append(cast_node)
    new_tvis.append(
        onnx.helper.make_tensor_value_info(
            "attention_mask_casted",
            onnx.TensorProto.UINT32,
            [1, 1],
        )
    )

    reshape_node = onnx.helper.make_node(
        "Reshape",
        name="attn_mask_reshape",
        inputs=["attention_mask_casted", "attention_mask_const"],
        outputs=["attention_mask_const_uint"],
    )
    new_tvis.append(
        onnx.helper.make_tensor_value_info(
            "attention_mask_const_uint",
            onnx.TensorProto.UINT32,
            [1],
        )
    )
    new_nodes.append(reshape_node)

    return new_nodes, new_tvis


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    # fuse_qk_mha = params.get_bool_attr("fuse_qk_mha", True)
    domain = params.get_domain("FLATMHAMDS")

    new_nodes = []
    q_matmul = subgraph[0]
    k_matmul = subgraph[1] if len(subgraph) == 4 else subgraph[2]
    v_matmul = subgraph[-2]
    gqa = subgraph[-1]
    # assuming matmulnbits have weights, scales, zero points, g_idx, and bias
    assert len(q_matmul.input) == len(k_matmul.input) == len(v_matmul.input)
    assert len(q_matmul.input) == 6, len(q_matmul.input)
    assert q_matmul.input[0] == k_matmul.input[0] == v_matmul.input[0]

    if gqa.input[10]:
        _logger.warning(
            f"GQA node {gqa.name} has non-empty attention_bias which is not supported for fusion. The model may be inaccurate."
        )

    new_tvis = []
    new_initializers = []

    v_matmul_shape = ryzenai_onnx_utils.matcher.get_shape(v_matmul.output[0], extractor)
    present_k_shape = ryzenai_onnx_utils.matcher.get_shape(gqa.output[1], extractor)
    present_v_shape = ryzenai_onnx_utils.matcher.get_shape(gqa.output[2], extractor)

    v_matmul.attribute.extend(
        [
            onnx.helper.make_attribute("head_num", present_v_shape[1]),
            onnx.helper.make_attribute("use_gm", 1),
        ]
    )

    replace_output_shape(
        extractor.graph,
        gqa.output[1],
        ryzenai_onnx_utils.matcher.get_dtype(gqa.output[1], extractor),
        present_k_shape,
    )
    replace_output_shape(
        extractor.graph,
        gqa.output[2],
        ryzenai_onnx_utils.matcher.get_dtype(gqa.output[2], extractor),
        present_v_shape,
    )

    assert isinstance(present_v_shape[1], int) and isinstance(present_v_shape[3], int)
    assert present_v_shape[0] == v_matmul_shape[0]
    assert present_v_shape[1] * present_v_shape[3] == v_matmul_shape[2]
    reshaped_shape = [present_v_shape[0], present_v_shape[1], 1, present_v_shape[3]]
    reshaped_output = v_matmul.output[0] + ".reshaped"
    v_matmul_dtype = ryzenai_onnx_utils.matcher.get_dtype(v_matmul.output[0], extractor)
    reshape, reshape_tvis, reshape_tensors = ryzenai_onnx_utils.transform.reshape.add_reshape(
        v_matmul.output[0],
        "present_v_reshape",
        reshaped_output,
        v_matmul_dtype,
        v_matmul_shape,
        reshaped_shape,
    )
    new_nodes.append(reshape)
    new_tvis.extend(reshape_tvis)
    new_initializers.append(reshape_tensors)

    pad_tensor = onnx.helper.make_tensor(
        "pad_tensor",
        onnx.TensorProto.INT64,
        [8],
        # this is a placeholder that should get removed when the op is replaced
        [0, 0, 0, 0, 0, 0, 4096 - 1, 0],
    )
    new_initializers.append(pad_tensor)
    pad = onnx.helper.make_node(
        "Pad",
        inputs=[reshaped_output, "pad_tensor"],
        outputs=[gqa.output[2]],
        name=v_matmul.name + ".pad",
    )
    new_nodes.append(pad)

    output_shape = list(ryzenai_onnx_utils.matcher.get_shape(gqa.input[0], extractor))
    output_dtype = ryzenai_onnx_utils.matcher.get_dtype(gqa.input[0], extractor)
    pre_cast_q, pre_cast_q_tvi = add_cast_dtype_to_bfloat16_auto(
        gqa.input[0], pass_id, domain, extractor, output_shape, output_dtype
    )
    new_nodes.extend(pre_cast_q)
    new_tvis.extend(pre_cast_q_tvi)
    output_shape = list(ryzenai_onnx_utils.matcher.get_shape(gqa.input[1], extractor))
    output_dtype = ryzenai_onnx_utils.matcher.get_dtype(gqa.input[1], extractor)
    pre_cast_k, pre_cast_k_tvi = add_cast_dtype_to_bfloat16_auto(
        gqa.input[1], pass_id, domain, extractor, output_shape, output_dtype
    )
    new_nodes.extend(pre_cast_k)
    new_tvis.extend(pre_cast_k_tvi)
    output_shape = list(ryzenai_onnx_utils.matcher.get_shape(gqa.input[2], extractor))
    output_dtype = ryzenai_onnx_utils.matcher.get_dtype(gqa.input[2], extractor)
    pre_cast_v, pre_cast_v_tvi = add_cast_dtype_to_bfloat16_auto(
        gqa.input[2], pass_id, domain, extractor, output_shape, output_dtype
    )
    new_nodes.extend(pre_cast_v)
    new_tvis.extend(pre_cast_v_tvi)

    if ryzenai_onnx_utils.matcher.get_dtype(gqa.input[3], extractor) != onnx.TensorProto.BFLOAT16:
        pre_cast_past_k, pre_cast_past_k_tvi = add_cast_dtype_to_bfloat16_auto(gqa.input[3], pass_id, domain, extractor)
        new_nodes.extend(pre_cast_past_k)
        new_tvis.extend(pre_cast_past_k_tvi)

        pre_cast_past_v, pre_cast_past_v_tvi = add_cast_dtype_to_bfloat16_auto(gqa.input[4], pass_id, domain, extractor)
        new_nodes.extend(pre_cast_past_v)
        new_tvis.extend(pre_cast_past_v_tvi)

        # kv_inputs = [pre_cast_past_k[0].output[0], pre_cast_past_v[0].output[0]]
    # else:
    # kv_inputs = [gqa.input[3], gqa.input[4]]

    # use a common tensor across the whole model
    sin_cache_name = gqa.input[8]
    cos_cache_name = gqa.input[7]
    tensor_name = sin_cache_name + "_" + cos_cache_name
    sin_cos_exists = ryzenai_onnx_utils.matcher.find_consts(tensor_name, extractor.graph)
    if not sin_cos_exists:
        sin_cos_cache, sin_cos_cache_tvi = create_sin_cos_cache(extractor, sin_cache_name, cos_cache_name, params)
        new_nodes.extend(sin_cos_cache)
        new_tvis.extend(sin_cos_cache_tvi)

    attention_mask_exists = ryzenai_onnx_utils.matcher.find_nodes_by_output(
        "attention_mask_const_uint", extractor.graph
    )
    if not attention_mask_exists:
        attn_mask_nodes, attn_mask_tvis = add_attention_mask()
        new_nodes.extend(attn_mask_nodes)
        new_tvis.extend(attn_mask_tvis)

    new_inputs = [pre_cast_q[0].output[0], pre_cast_k[0].output[0], gqa.output[2]]
    new_inputs.append("sin_cos_cache_prefill_slice" + tensor_name)
    # new_inputs.extend(
    #    [
    #        # past key and value
    #        *kv_inputs,
    #        # attn mask - this should be discovered by tracing back gqa.input[5] to the model input
    #        "attention_mask_const_uint",
    #        # sin cos cache
    #        tensor_name,
    #    ]
    # )
    past_k_shape = ryzenai_onnx_utils.matcher.get_shape(gqa.input[3], extractor)
    kv_num_heads = past_k_shape[1]
    num_heads = onnx.helper.get_node_attr_value(gqa, "num_heads")
    seq_len = output_shape[1]
    total_seq_len = past_k_shape[2]
    # token_len = total_seq_len
    head_size = past_k_shape[3]
    # is_dyn = False
    # window_size = -1

    post_cast_output, post_cast_output_tvi = add_cast_bfloat16_to_dtype_auto(gqa.output[0], pass_id, domain, extractor)
    new_nodes.extend(post_cast_output)
    new_tvis.extend(post_cast_output_tvi)

    if ryzenai_onnx_utils.matcher.get_dtype(gqa.output[1], extractor) != onnx.TensorProto.BFLOAT16:
        post_cast_present_k, post_cast_present_k_tvi = add_cast_bfloat16_to_dtype_auto(
            gqa.output[1], pass_id, domain, extractor
        )
        new_nodes.extend(post_cast_present_k)
        new_tvis.extend(post_cast_present_k_tvi)

        kv_output = post_cast_present_k[0].input[0]
    else:
        kv_output = gqa.output[1]

    new_outputs = [post_cast_output[0].input[0], kv_output]

    new_node = onnx.helper.make_node(
        "FLATMHAMDS",
        inputs=new_inputs,
        outputs=new_outputs,
        name=gqa.name,
        domain=domain,
    )
    ryzenai_onnx_utils.matcher.copy_attributes(gqa, new_node)

    kv_num_heads = past_k_shape[1]
    num_heads = onnx.helper.get_node_attr_value(gqa, "num_heads")
    seq_len = output_shape[1]
    total_seq_len = past_k_shape[2]

    head_size = past_k_shape[3]

    input_shapes = [num_heads, kv_num_heads, seq_len, head_size, total_seq_len]
    if ryzenai_onnx_utils.matcher.has_attribute(gqa, "rotary_embedding_dim"):
        rope_dim = onnx.helper.get_node_attr_value(gqa, "rotary_embedding_dim")
        ryzenai_onnx_utils.matcher.add_attribute(new_node, "rotary_embedding_dim", rope_dim)
        if rope_dim != head_size:
            ryzenai_onnx_utils.matcher.add_attribute(new_node, "emb_dim", rope_dim)
        # input_shapes.append(rope_dim)
    ryzenai_onnx_utils.matcher.add_attribute(
        new_node,
        "input_shape",
        input_shapes,
    )

    ryzenai_onnx_utils.matcher.add_attribute(new_node, "in_dtypes", ["uint16", "uint16"])
    ryzenai_onnx_utils.matcher.add_attribute(new_node, "out_dtypes", ["uint16"])
    ryzenai_onnx_utils.matcher.add_attribute(new_node, "op_version", "aie4_v1")
    match_index = int(pass_id.split("_")[-1])
    buffer_factor = params.attributes.get("buffer_factor", 4)
    buffer_offset = (match_index) * buffer_factor
    alias_offset = (match_index) * 2
    external_buffers = []
    # present k
    external_buffers.extend([5, 0, buffer_offset, alias_offset])
    # present v
    external_buffers.extend([2, 0, buffer_offset + 1, alias_offset + 1])
    ryzenai_onnx_utils.matcher.add_attribute(new_node, "external_buffers", external_buffers)

    new_nodes.append(new_node)
    new_nodes.extend(subgraph[:-1])
    return new_nodes, new_initializers, new_tvis


PATTERN = [
    SubPass(
        "Basic",
        [
            "MatMulNBits([?,?,?,?,?], [a3])",  # q
            "MatMulNBits([?,?,?,?,?], [a4])",  # k
            "MatMulNBits([?,?,?,?,?], [a2])",  # v
            "GroupQueryAttention([a3,a4,a2,?,?,?,?,?,?], [?,?,?])",
        ],
    ),
    SubPass(
        "gqa_rmsnorm",
        [
            "MatMulNBits([?,?,?,?,?], [a0])",  # q
            "SimplifiedLayerNormalization([a0,?], d0)",
            "MatMulNBits([?,?,?,?,?], [c1])",  # k
            "SimplifiedLayerNormalization([c1,?], d1)",
            "MatMulNBits([?,?,?,?,?], [a2])",  # v
            "GroupQueryAttention([d0,d1,a2,?,?,?,?,?,?], [?,?,?])",
        ],
    ),
]
REPLACEMENT = replacement
