# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

import onnx
import ryzenai_dynamic_dispatch.onnx_graph as og

import ryzenai_onnx_utils.utils
from ryzenai_onnx_utils.typing import PassOutputArgs, SubPass


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    mul_func = int(og.StateOperation.MUL)
    mha = subgraph[-1]

    # TODO(varunsh): this is assuming the pass_id will be separated by underscores
    # get the count of how many passes have run and use that to offset the indices below
    # this is also assuming the order of the subpasses below
    match_index = int(pass_id.split("_")[-1])
    buffer_offset = match_index * 4
    alias_offset = match_index * 2

    if ryzenai_onnx_utils.matcher.has_attribute(mha, "external_buffers"):
        return subgraph, [], None

    has_dynamic_attention_mask = any(x == "attention_mask_padded" for x in mha.input)
    attention_mask_offset = 1 if has_dynamic_attention_mask else 0

    external_buffers = []
    ort_offset = 0
    fuse_qk_mha = params.get_bool_attr("fuse_qk_mha", True)
    if not fuse_qk_mha:
        # if qk is not fused, there's an extra input for k
        ort_offset = 1
    pos_offset = 0
    if params.get_bool_attr("dyn_pos_ids", False):
        ryzenai_onnx_utils.matcher.add_attribute(mha, "dyn_pos_ids", 1)
        pos_offset = 1

    window_offset_input = 0
    window_offset_buffer = 0
    # flatmha with window enabled has one more input, this check is to see if sliding window is enabled
    if len(mha.input) > (6 + ort_offset + pos_offset):
        window_offset_input = 2
        window_offset_buffer = 1

    if mha.op_type == "FLATMHAMDS":
        past_k_id = 3
        rope_size = 8
        ort_offset = 0
        attention_mask_offset = 1
    else:
        past_k_id = 1
        rope_size = 2

    # first is the onnx arg index (inputs + outputs) and second is buffer index,
    # third is index in the buffer, fourth is an alias index
    present_k_shape = ryzenai_onnx_utils.matcher.get_shape(mha.output[1], extractor)
    if ryzenai_onnx_utils.matcher.has_attribute(mha, "split_ext_buf"):
        split_ext_buf = onnx.helper.get_node_attr_value(mha, "split_ext_buf")
    else:
        split_ext_buf = False
    sin_cos_arg_index = 4 + ort_offset
    past_k_arg_index = past_k_id + ort_offset
    past_v_arg_index = 2 + ort_offset
    present_k_arg_index = 6 + ort_offset + attention_mask_offset + window_offset_input + pos_offset
    if split_ext_buf:
        # if we're splitting the KV cache into separate buffers per layer, then
        # the buffer indices and aliases all change
        external_buffers.extend([sin_cos_arg_index, window_offset_buffer, 0, 0])  # sin/cos cache
        external_buffers.extend([past_k_arg_index, alias_offset + window_offset_buffer + 1, 0, 0])  # past k
        external_buffers.extend([past_v_arg_index, alias_offset + window_offset_buffer + 2, 0, 0])  # past v
        external_buffers.extend([present_k_arg_index, alias_offset + window_offset_buffer + 1, 1, 0])  # present k
    else:
        external_buffers.extend([sin_cos_arg_index, 1 + window_offset_buffer, 0, 0])  # sin/cos cache
        external_buffers.extend([past_k_arg_index, 0, buffer_offset + 0, alias_offset + 0])  # past k
        external_buffers.extend([past_v_arg_index, 0, buffer_offset + 1, alias_offset + 1])  # past v
        external_buffers.extend([present_k_arg_index, 0, buffer_offset + 2, alias_offset + 0])  # present k
    ryzenai_onnx_utils.matcher.add_attribute(mha, "external_buffers", external_buffers)
    # [onnx_arg_index, state_table_idx, function, function_arg]
    # for LLMs, there's only one state table so set it to zero here

    present_k_shape = ryzenai_onnx_utils.matcher.get_shape(mha.output[1], extractor)
    state_idx = 1 if pos_offset else 0
    if window_offset_input > 0 and pos_offset:
        state_idx = 2
    # sin/cos
    sin_cos_shape = ryzenai_onnx_utils.matcher.get_shape(mha.input[4 + ort_offset], extractor)
    ryzenai_onnx_utils.matcher.add_attribute(
        mha, "update_tensor_offsets", [4 + ort_offset, state_idx, mul_func, sin_cos_shape[-1] * rope_size]
    )
    if window_offset_input > 0:
        # if op has window_size supported in NPU, we should update past k v state
        ryzenai_onnx_utils.matcher.append_value_in_attribute(
            mha, "update_tensor_offsets", [1 + ort_offset, 1, mul_func, present_k_shape[-1] * 2]
        )
        ryzenai_onnx_utils.matcher.append_value_in_attribute(
            mha, "update_tensor_offsets", [2 + ort_offset, 1, mul_func, present_k_shape[-1] * 2]
        )

    # present_k
    ryzenai_onnx_utils.matcher.append_value_in_attribute(
        mha,
        "update_tensor_offsets",
        [
            6 + ort_offset + attention_mask_offset + window_offset_input + pos_offset,
            0,
            mul_func,
            present_k_shape[-1] * 2,
        ],
    )
    return subgraph, [], None


PATTERN = [
    SubPass("FLATMHAMDS", ["FLATMHAMDS([a0,?,?,?,?], [?,?])"]),
    SubPass("FLATMHA", ["FLATMHA([a0,?,?,?,?], [?,?])"]),
]
REPLACEMENT = [replacement] * 2
