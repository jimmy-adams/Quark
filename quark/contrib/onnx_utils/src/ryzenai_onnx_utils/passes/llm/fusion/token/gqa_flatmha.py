# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass replaces the q, k, v MatMulNBits and GQA pattern with a DD FlatMHA
operator for DD fusion. It can optionally fuse the qk matmulnbits into one as
well or keep them separate depending on the inputs of FLATMHA.
"""

import contextlib
import logging
from collections.abc import Sequence

import ml_dtypes
import numpy as np
import onnx

import ryzenai_onnx_utils.matcher
import ryzenai_onnx_utils.strategy_builder as strategy_builder
import ryzenai_onnx_utils.transform
import ryzenai_onnx_utils.transform.reshape
from ryzenai_onnx_utils.transform.cast import (
    add_cast_bfloat16_to_dtype_auto,
    add_cast_dtype_to_bfloat16_auto,
)
from ryzenai_onnx_utils.typing import PassOutputArgs, ShapeType, SubPass, is_static_shape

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
    extractor: onnx.utils.Extractor,
    sin_name: str,
    cos_name: str,
    mladf_version: strategy_builder.MladfVersion,
    pos_ids: str,
) -> tuple[list[onnx.NodeProto], list[onnx.TensorProto], list[onnx.ValueInfoProto], str]:
    """
    Build sin/cos rope cache and return it as an initializer (not a Constant node)
    so the partitioner can store it in external data and ORT can reduce peak memory
    (e.g. via mmap or lazy load) instead of loading the full buffer inline.
    """
    new_tvis = []
    # # gemma3-4B-text has no rope cache named "sin_cache_local" and "cos_cache_local"
    sin_cache = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(sin_name, extractor)
    cos_cache = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(cos_name, extractor)
    tensor_name = sin_name + "_" + cos_name

    is_aie4 = mladf_version == strategy_builder.MladfVersion.AIE4_V1
    if is_aie4:
        sin_cache = np.expand_dims(sin_cache, axis=1)
        cos_cache = np.expand_dims(cos_cache, axis=1)
    sin_cos_cache = np.concatenate((cos_cache, sin_cache), 1)

    if is_aie4:
        sin_cos_cache = sin_cos_cache.astype(np.float32)
        tensor_dtype = onnx.TensorProto.FLOAT
    else:
        if sin_cos_cache.dtype != ml_dtypes.bfloat16:
            sin_cos_cache = sin_cos_cache.astype(ml_dtypes.bfloat16)
        tensor_dtype = onnx.TensorProto.BFLOAT16

    sin_cos_cache_tensor = onnx.helper.make_tensor(
        tensor_name,
        tensor_dtype,
        sin_cos_cache.shape,
        sin_cos_cache.tobytes(),
        True,
    )
    new_tvi = onnx.helper.make_tensor_value_info(
        tensor_name,
        tensor_dtype,
        sin_cos_cache.shape,
    )
    new_tvis.append(new_tvi)

    extra_nodes = []
    # if dynamic pos_ids are being used, we need to use that to slice the cache instead of using
    # the attention mask
    if pos_ids:
        attn_mask_name = "pos_ids_squeezed"
        reshape_shape_node, reshape_shape_tvi = ryzenai_onnx_utils.matcher.get_integer_const_by_value(1, extractor)
        if reshape_shape_node is not None and reshape_shape_tvi is not None:
            extra_nodes.append(reshape_shape_node)
            new_tvis.append(reshape_shape_tvi)
        reshape_node = onnx.helper.make_node(
            "Reshape",
            inputs=[pos_ids, "const_1"],
            outputs=[attn_mask_name],
            name="pos_ids_reshape_to_1d",
        )
        extra_nodes.append(reshape_node)
        new_tvis.append(onnx.helper.make_tensor_value_info(attn_mask_name, onnx.TensorProto.INT64, [1]))
    else:
        # this name comes from hybrid_llm_pad_attention_mask pass
        attn_mask_name = "attention_mask_const_int64"
    sliced_rope_name, slice_nodes, slice_inits, slice_tvis = add_rope_cache_slice(
        sin_cos_cache_tensor, attn_mask_name, extractor
    )
    new_tvis.extend(slice_tvis)
    new_initializers = [sin_cos_cache_tensor, *slice_inits]
    return [*extra_nodes, *slice_nodes], new_initializers, new_tvis, sliced_rope_name


def add_attention_mask(extractor: onnx.utils.Extractor) -> tuple[list[onnx.NodeProto], list[onnx.ValueInfoProto]]:
    new_nodes = []
    new_tvis = []

    # `const_1` is shared: used both as the ReduceSum axis and the Reshape target shape.
    const_node, const_tvi = ryzenai_onnx_utils.matcher.get_integer_const_by_value(1, extractor)
    if const_node is not None:
        new_nodes.append(const_node)
        new_tvis.append(const_tvi)

    # Compute the number of valid tokens by summing the attention_mask along axis 1.
    # This avoids relying on any model-specific intermediate node name.
    reduce_sum_node = onnx.helper.make_node(
        "ReduceSum",
        inputs=["attention_mask", "const_1"],
        outputs=["attention_mask_reduced"],
        name="attn_mask_reduce_sum",
        keepdims=1,
    )
    new_nodes.append(reduce_sum_node)
    new_tvis.append(
        onnx.helper.make_tensor_value_info(
            "attention_mask_reduced",
            onnx.TensorProto.INT64,
            [1, 1],
        )
    )

    cast_node = onnx.helper.make_node(
        "Cast",
        inputs=["attention_mask_reduced"],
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
        inputs=["attention_mask_casted", "const_1"],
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


def add_rope_cache_slice(
    rope_cache_tensor: onnx.TensorProto,
    attention_mask_name: str,
    extractor: onnx.utils.Extractor,
) -> tuple[str, list[onnx.NodeProto], list[onnx.TensorProto], list[onnx.ValueInfoProto]]:
    """
    Slice rope cache (sin/cos) [max_len, head_num] to [1, head_num] at the position
    given by attention_mask_name. Same style as the prune slice in
    hybrid_llm_to_dd/rotary_embedding (create_sin_cos_cache): one Slice on axis 0
    with starts=position, ends=position+1.

    Returns:
        (sliced_tensor_name, new_nodes, new_initializers, new_tvis)
    """
    new_nodes = []
    new_initializers = []
    new_tvis = []

    rope_cache_name = rope_cache_tensor.name

    # ends = position + 1 (single row at position, same as prune slice)
    rope_starts_name = "rope_slice_starts"
    try:
        ryzenai_onnx_utils.matcher.get_dtype(rope_starts_name, extractor)
    except ValueError:
        const_1, const_1_tvi = ryzenai_onnx_utils.matcher.get_integer_const_by_value(1, extractor)
        if const_1 is not None and const_1_tvi is not None:
            new_nodes.append(const_1)
            new_tvis.append(const_1_tvi)
        one_const_name = "const_1"
        sub_start = onnx.helper.make_node(
            "Sub",
            inputs=[attention_mask_name, one_const_name],
            outputs=[rope_starts_name],
            name="rope_slice_starts_sub",
        )
        new_nodes.append(sub_start)
        new_tvis.append(onnx.helper.make_tensor_value_info(rope_starts_name, onnx.TensorProto.INT64, [1]))
        const_0, const_0_tvi = ryzenai_onnx_utils.matcher.get_integer_const_by_value(0, extractor)
        if const_0 is not None and const_0_tvi is not None:
            new_nodes.append(const_0)
            new_tvis.append(const_0_tvi)
    zero_const_name = "const_0"

    # Single-axis Slice: [position : position+1] on axis 0 -> [1, head_num]
    sliced_rope_cache_name = f"{rope_cache_name}_sliced"
    slice_node = onnx.helper.make_node(
        "Slice",
        inputs=[rope_cache_name, rope_starts_name, attention_mask_name, zero_const_name],
        outputs=[sliced_rope_cache_name],
        name=f"{rope_cache_name}_slice",
    )
    new_nodes.append(slice_node)

    # Output shape: [1, head_num]
    sliced_rope_shape = list(ryzenai_onnx_utils.matcher.get_shape(rope_cache_tensor))
    sliced_rope_shape[0] = 1
    rope_dtype = ryzenai_onnx_utils.matcher.get_dtype(rope_cache_tensor)
    new_tvis.append(onnx.helper.make_tensor_value_info(sliced_rope_cache_name, rope_dtype, sliced_rope_shape))
    return sliced_rope_cache_name, new_nodes, new_initializers, new_tvis


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    mladf_version = params.attributes["mladf_version"]
    fuse_qk_mha = params.get_bool_attr("fuse_qk_mha", True)
    domain = params.get_domain("FLATMHA")

    new_nodes = []
    if len(subgraph) == 4:
        q_matmul = subgraph[0]
        k_matmul = subgraph[1]
        v_matmul = subgraph[2]
        gqa = subgraph[3]
    elif len(subgraph) == 6:
        q_matmul = subgraph[0]
        k_matmul = subgraph[2]
        v_matmul = subgraph[4]
        gqa = subgraph[5]
        assert not fuse_qk_mha, "Cannot fuse qk matmulnbits when SLN is present"
        # add back the SLNs
        new_nodes.append(subgraph[1])
        new_nodes.append(subgraph[3])
    else:
        raise ValueError(f"Unexpected subgraph length: {len(subgraph)}")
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
    output_shape = list(ryzenai_onnx_utils.matcher.get_shape(q_matmul.output[0], extractor))
    if fuse_qk_mha:
        qk_weights_tensor, weights_tvi = concatenate_initializers(q_matmul, k_matmul, 1, extractor)
        qk_scales_tensor, scales_tvi = concatenate_initializers(q_matmul, k_matmul, 2, extractor)
        qk_zp_tensor, zp_tvi = concatenate_initializers(q_matmul, k_matmul, 3, extractor)

        qk_bias_tensor, bias_tvi = concatenate_initializers(q_matmul, k_matmul, 5, extractor)
        new_tvis.extend([weights_tvi, scales_tvi, zp_tvi, bias_tvi])
        qk_inputs = [
            q_matmul.input[0],
            qk_weights_tensor.name,
            qk_scales_tensor.name,
            qk_zp_tensor.name,
            "",  # assuming g_idx is not used
            qk_bias_tensor.name,
        ]
        new_initializers.extend([qk_weights_tensor, qk_scales_tensor, qk_zp_tensor, qk_bias_tensor])

        qk_output_name = q_matmul.output[0].replace("q_proj", "qk_proj")

        qk_matmul = onnx.helper.make_node(
            "MatMulNBits",
            inputs=qk_inputs,
            outputs=[qk_output_name],
            domain=q_matmul.domain,
            name=f"MatMulNBits_{pass_id}",
        )

        with contextlib.suppress(ValueError):
            qk_matmul.attribute.append(get_qk_attribute((q_matmul, k_matmul), "accuracy_level", True))
        qk_matmul.attribute.append(get_qk_attribute((q_matmul, k_matmul), "bits", True))
        qk_matmul.attribute.append(get_qk_attribute((q_matmul, k_matmul), "block_size", True))
        qk_matmul.attribute.append(get_qk_attribute((q_matmul, k_matmul), "K", True))
        qk_matmul.attribute.append(get_qk_attribute((q_matmul, k_matmul), "N", False))

        new_nodes.append(qk_matmul)

        output_shape[-1] = onnx.helper.get_node_attr_value(qk_matmul, "N")
        output_dtype = ryzenai_onnx_utils.matcher.get_dtype(q_matmul.output[0], extractor)
        output_tvi = onnx.helper.make_tensor_value_info(
            qk_output_name,
            output_dtype,
            output_shape,
        )
        new_tvis.append(output_tvi)
    else:
        new_nodes.append(q_matmul)
        new_nodes.append(k_matmul)
    past_k_shape = ryzenai_onnx_utils.matcher.get_shape(gqa.input[3], extractor)
    kv_num_heads = past_k_shape[1]
    num_heads = onnx.helper.get_node_attr_value(gqa, "num_heads")
    # Enable split external buffers when a single KV buffer would exceed 4GB / total KV
    # tensor count (so that all KV tensors fit within 4GB total when split per layer).
    # there may be binding costs associated with splitting the external buffers
    # so it's not enabled yet for all models (though it could) until it can be
    # benchmarked
    BUFFER_4G_BYTES = 4 * 1024**3
    total_kv_tensors = sum(1 for out in extractor.graph.output if "present" in out.name)
    if total_kv_tensors > 0 and is_static_shape(past_k_shape):
        kv_dtype = ryzenai_onnx_utils.matcher.get_dtype(gqa.input[3], extractor)
        dtype_bytes = ryzenai_onnx_utils.matcher.tensor_dtype_to_np_dtype(kv_dtype).itemsize
        kv_buffer_size_bytes = int(np.prod(past_k_shape)) * dtype_bytes
        max_buf_per_tensor = BUFFER_4G_BYTES / total_kv_tensors
        split_ext_buf = kv_buffer_size_bytes >= max_buf_per_tensor
    else:
        # Fallback when shape is dynamic or no present_k outputs (e.g. subgraph)
        seq_len = past_k_shape[2] if len(past_k_shape) > 2 else 0
        split_ext_buf = kv_num_heads == num_heads and isinstance(seq_len, int) and seq_len > 4096
    # this assumes that this operator will be offloaded to NPU or else it will
    # be an error as an unknown attribute.
    ryzenai_onnx_utils.matcher.add_attribute(v_matmul, "split_ext_buf", split_ext_buf)
    new_nodes.append(v_matmul)

    v_matmul_shape = ryzenai_onnx_utils.matcher.get_shape(v_matmul.output[0], extractor)
    present_k_shape = ryzenai_onnx_utils.matcher.get_shape(gqa.output[1], extractor)
    present_v_shape = ryzenai_onnx_utils.matcher.get_shape(gqa.output[2], extractor)

    if mladf_version == strategy_builder.MladfVersion.AIE4_V1:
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

    if fuse_qk_mha:
        pre_cast_qk, pre_cast_qk_tvi = add_cast_dtype_to_bfloat16_auto(
            qk_output_name, pass_id, domain, extractor, output_shape, output_dtype
        )
        new_nodes.extend(pre_cast_qk)
        new_tvis.extend(pre_cast_qk_tvi)
    else:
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

    if ryzenai_onnx_utils.matcher.get_dtype(gqa.input[3], extractor) != onnx.TensorProto.BFLOAT16:
        pre_cast_past_k, pre_cast_past_k_tvi = add_cast_dtype_to_bfloat16_auto(gqa.input[3], pass_id, domain, extractor)
        new_nodes.extend(pre_cast_past_k)
        new_tvis.extend(pre_cast_past_k_tvi)

        pre_cast_past_v, pre_cast_past_v_tvi = add_cast_dtype_to_bfloat16_auto(gqa.input[4], pass_id, domain, extractor)
        new_nodes.extend(pre_cast_past_v)
        new_tvis.extend(pre_cast_past_v_tvi)

        kv_inputs = [pre_cast_past_k[0].output[0], pre_cast_past_v[0].output[0]]
    else:
        kv_inputs = [gqa.input[3], gqa.input[4]]

    # use a common tensor across the whole model
    sin_cache_name = gqa.input[8]
    cos_cache_name = gqa.input[7]
    tensor_name = sin_cache_name + "_" + cos_cache_name
    sin_cos_exists = ryzenai_onnx_utils.matcher.is_initializer(tensor_name, extractor)
    tensor_name = tensor_name + "_sliced"
    attention_mask_exists = ryzenai_onnx_utils.matcher.find_nodes_by_output(
        "attention_mask_const_uint", extractor.graph
    )
    if not attention_mask_exists:
        attn_mask_nodes, attn_mask_tvis = add_attention_mask(extractor)
        new_nodes.extend(attn_mask_nodes)
        new_tvis.extend(attn_mask_tvis)

    if not sin_cos_exists:
        if not ryzenai_onnx_utils.matcher.is_initializer(
            sin_cache_name, extractor
        ) or not ryzenai_onnx_utils.matcher.is_initializer(cos_cache_name, extractor):
            # use name from hybrid_llm_pad_sin_cos_cache pass
            tensor_name = "sin_cos_cache_padded"
        else:
            use_dyn_pos_ids = params.get_bool_attr("dyn_pos_ids", False)
            pos_ids = gqa.input[9] if use_dyn_pos_ids else ""
            nodes, sin_cos_inits, sin_cos_cache_tvi, tensor_name = create_sin_cos_cache(
                extractor, sin_cache_name, cos_cache_name, mladf_version, pos_ids
            )
            new_nodes.extend(nodes)
            new_initializers.extend(sin_cos_inits)
            new_tvis.extend(sin_cos_cache_tvi)

    new_inputs = [pre_cast_qk[0].output[0]] if fuse_qk_mha else [pre_cast_q[0].output[0], pre_cast_k[0].output[0]]

    if mladf_version == strategy_builder.MladfVersion.AIE4_V1:
        new_inputs.extend(
            [
                # past value then past key
                *kv_inputs[::-1],
                # sin cos cache
                tensor_name,
                # attn mask - this should be discovered by tracing back gqa.input[5] to the model input
                "attention_mask_const_uint",
            ]
        )
    else:
        new_inputs.extend(
            [
                # past key and value
                *kv_inputs,
                # attn mask - this should be discovered by tracing back gqa.input[5] to the model input
                "attention_mask_const_uint",
                # sin cos cache
                tensor_name,
            ]
        )
    total_seq_len = past_k_shape[2]
    token_len = total_seq_len
    head_size = past_k_shape[3]
    is_dyn = False
    window_size = -1
    if (
        ryzenai_onnx_utils.matcher.has_attribute(gqa, "local_window_size")
        and mladf_version != strategy_builder.MladfVersion.AIE4_V1
    ):
        # TODO get sink value from attr
        window_size = onnx.helper.get_node_attr_value(gqa, "local_window_size")
        # TODO some models have a large window, so just make it work for small window
        # we also need txns to exist for window sizes so enable as they come
        if window_size > 0 and window_size != 1024:
            _logger.warning(f"NPU GQA does not support window size {window_size}, setting window size to -1")
            window_size = -1
            ryzenai_onnx_utils.matcher.add_attribute(gqa, "local_window_size", -1)
        if window_size > 0:
            const_exist = ryzenai_onnx_utils.matcher.find_consts("window_size", extractor.graph)
            if not const_exist:
                # if op doesn't has sink, NPU flatmha needs 0xff7f for const buffer initialization
                sink = onnx.helper.make_tensor(
                    "mha_sink", onnx.TensorProto.INT32, [num_heads], np.full(num_heads, 0xFF7F, dtype=np.int32)
                )
                new_initializers.append(sink)
                dummy_input = onnx.helper.make_tensor(
                    "window_size", onnx.TensorProto.INT32, [1, window_size], np.zeros([1, window_size], dtype=np.uint32)
                )
                window_node = onnx.helper.make_node(
                    "Constant",
                    inputs=[],
                    outputs=["window_size"],
                    value=dummy_input,
                    name="window_input",
                )
                new_tvi = onnx.helper.make_tensor_value_info(
                    "window_size",
                    onnx.TensorProto.INT32,
                    [1, window_size],
                )
                new_nodes.append(window_node)
                new_tvis.append(new_tvi)
            new_inputs.append("mha_sink")
            new_inputs.append("window_size")
    # if model has local_window_size, dynamic list is disabled as the curr shape used in dynamic list is fixed to window_size
    if (
        "dynamic_shape_list" in params.attributes
        and "attention_mask_padded" in params.attributes["dynamic_shape_list"][0]
        and window_size < 0
    ):
        if mladf_version != strategy_builder.MladfVersion.AIE4_V1:
            new_inputs.append("attention_mask_padded")
        mask_shape = ryzenai_onnx_utils.matcher.get_shape("attention_mask_padded", extractor)
        token_len = mask_shape[1]
        is_dyn = True
        if params.get_bool_attr("dyn_pos_ids", False):
            new_inputs.append(gqa.input[9])  # pos_ids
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
    op_type = "FLATMHAMDS" if mladf_version == strategy_builder.MladfVersion.AIE4_V1 else "FLATMHA"
    new_node = onnx.helper.make_node(
        op_type,
        inputs=new_inputs,
        outputs=new_outputs,
        name=gqa.name,
        domain=domain,
    )
    ryzenai_onnx_utils.matcher.copy_attributes(gqa, new_node)
    seq_len = output_shape[1]
    if seq_len != 1:
        _logger.warning(
            f"Expected sequence length of 1 for {gqa.name}, but got {seq_len}. Setting sequence length to 1."
        )
        seq_len = 1
    total_seq_len = past_k_shape[2]

    if window_size > 0:
        token_len = window_size
        ryzenai_onnx_utils.matcher.add_attribute(new_node, "sliding_window", True)
    head_size = past_k_shape[3]
    if is_dyn or window_size > 0:
        input_shapes = [kv_num_heads, num_heads, seq_len, token_len, head_size, total_seq_len]
    else:
        input_shapes = [kv_num_heads, num_heads, seq_len, total_seq_len, head_size]
    rope_dim = 0
    if ryzenai_onnx_utils.matcher.has_attribute(gqa, "rotary_embedding_dim"):
        rope_dim = onnx.helper.get_node_attr_value(gqa, "rotary_embedding_dim")

    if mladf_version == strategy_builder.MladfVersion.AIE4_V1:
        if rope_dim != head_size:
            ryzenai_onnx_utils.matcher.add_attribute(new_node, "rotary_embedding_dim", rope_dim)
            ryzenai_onnx_utils.matcher.add_attribute(new_node, "emb_dim", rope_dim)
        input_shapes = [num_heads, kv_num_heads, 1, head_size, total_seq_len]
    elif rope_dim != 0:
        ryzenai_onnx_utils.matcher.add_attribute(new_node, "rotary_embedding_dim", rope_dim)
        input_shapes.append(rope_dim)

    ryzenai_onnx_utils.matcher.add_attribute(
        new_node,
        "input_shape",
        input_shapes,
    )

    if mladf_version == strategy_builder.MladfVersion.AIE4_V1:
        ryzenai_onnx_utils.matcher.add_attribute(new_node, "token_phase", 1)
        ryzenai_onnx_utils.matcher.add_attribute(new_node, "in_dtypes", ["uint16", "uint16"])
        ryzenai_onnx_utils.matcher.add_attribute(new_node, "out_dtypes", ["uint16"])
        ryzenai_onnx_utils.matcher.add_attribute(new_node, "op_version", "aie4_v1")
        ryzenai_onnx_utils.matcher.add_attribute(new_node, "attention_mask_padded", token_len)
        ryzenai_onnx_utils.matcher.add_attribute(new_node, "seq_pad", 2048)

    if not fuse_qk_mha:
        ryzenai_onnx_utils.matcher.add_attribute(new_node, "split_qk", 1)
    lora = params.get_bool_attr("lora", False)
    if lora:
        ryzenai_onnx_utils.matcher.add_attribute(new_node, "lora", lora)
    enable_ctrl_pkt = params.get_bool_attr("enable_ctrl_pkt", False)
    if enable_ctrl_pkt:
        ryzenai_onnx_utils.matcher.add_attribute(new_node, "enable_ctrl_pkt", enable_ctrl_pkt)
    pdi_id = int(params.attributes.get("pdi_id", 0))
    if pdi_id != 0:
        ryzenai_onnx_utils.matcher.add_attribute(new_node, "pdi_id", int(pdi_id))
    ryzenai_onnx_utils.matcher.add_attribute(new_node, "split_ext_buf", split_ext_buf)
    new_nodes.append(new_node)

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
        "Per-head normalization",
        [
            "MatMulNBits([?,?,?,?,?], [a0])",  # q
            "SimplifiedLayerNormalization([a0,?], b0)",
            "MatMulNBits([?,?,?,?,?], [a1])",  # k
            "SimplifiedLayerNormalization([a1,?], b1)",
            "MatMulNBits([?,?,?,?,?], [a2])",  # v
            "GroupQueryAttention([b0,b1,a2,?,?,?,?,?,?], [?,?,?])",
        ],
    ),
]
REPLACEMENT = replacement
