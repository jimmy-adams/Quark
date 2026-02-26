# Copyright (C) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.


import numpy as np
import onnx
from ryzenai_dynamic_dispatch import vision

import ryzenai_onnx_utils
from ryzenai_onnx_utils.matcher import (
    add_attribute,
    get_attribute,
    get_dtype,
    get_initializer_as_numpy,
    get_shape,
    is_initializer,
)
from ryzenai_onnx_utils.transform.cast import (
    add_cast_bfloat16_to_dtype,
    add_cast_dtype_to_bfloat16,
)
from ryzenai_onnx_utils.typing import PassOutputArgs


def is_supported_pattern(extractor: onnx.utils.Extractor, node: onnx.NodeProto) -> bool:
    # print(f"attn checking node name: {node.name}")
    # print("name: {}, num_heads: {}, input_batch: {}, output_batch: {}"\
    #       .format(node.name, num_heads, input_batch, output_batch))
    # return node.name == "Attention_0"
    return True


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    domain = params.get_domain("VAttention")
    attention_node = subgraph[0]

    # TODO
    if not is_supported_pattern(extractor, attention_node):
        return subgraph, [], None

    input_shape = get_shape(attention_node.input[0], extractor)
    attention_bias_shape = None
    if len(attention_node.input) == 6:
        attention_bias_shape = get_shape(attention_node.input[-1], extractor)
    output_shape = get_shape(attention_node.output[0], extractor)

    num_heads = get_attribute(attention_node, "num_heads")
    batch, seq_len, embed_dim = input_shape
    head_size = embed_dim // num_heads

    new_nodes = []
    new_inits = []
    new_tvis = []

    new_inputs = []

    # 1. input: add_cast_dtype_to_bfloat16
    inp = attention_node.input[0]
    pre_cast_output = inp + f".out_{pass_id}"
    input_shape = get_shape(inp, extractor)
    pre_cast, pre_cast_tvi = add_cast_dtype_to_bfloat16(
        inp,
        pre_cast_output,
        input_shape,
        domain,
        get_dtype(inp, extractor),
    )
    new_tvis.extend(pre_cast_tvi)
    new_nodes.extend(pre_cast)
    new_inputs.append(pre_cast_output)

    # 2. attention_bias: add_cast_dtype_to_bfloat16
    if attention_bias_shape is not None:
        attn_bias_inp = attention_node.input[-1]
        bias_pre_cast_output = attn_bias_inp + f".out_{pass_id}"
        bias_pre_cast, bias_pre_cast_tvi = add_cast_dtype_to_bfloat16(
            attn_bias_inp,
            bias_pre_cast_output,
            attention_bias_shape,
            domain,
            get_dtype(attn_bias_inp, extractor),
        )
        new_tvis.extend(bias_pre_cast_tvi)
        new_nodes.extend(bias_pre_cast)
        new_inputs.append(bias_pre_cast_output)

    # 3. wts: attention_shuffle_wts
    wts, bias = attention_node.input[1], attention_node.input[2]
    # Shuffle weights using the vision attention packing utility
    if is_initializer(wts, extractor) and is_initializer(bias, extractor):
        wts_data = get_initializer_as_numpy(wts, extractor).astype(np.float32)
        K, N = wts_data.shape
        bias_data = get_initializer_as_numpy(bias, extractor).astype(np.float32)
        shuffled_wts = vision.attention_shuffle_wts(wts_data, bias_data, K, N)
    else:
        raise ValueError("vision attention wts and bias must be initializers")

    wts_init_name = f"{wts}_shuffled_{pass_id}"
    wts_init_dtype = onnx.TensorProto.UINT8
    wts_init_shape = list(shuffled_wts.shape)
    wts_init_tvi = onnx.helper.make_tensor_value_info(
        name=wts_init_name, elem_type=wts_init_dtype, shape=wts_init_shape
    )
    wts_init_tensor = onnx.helper.make_tensor(
        name=wts_init_name, data_type=wts_init_dtype, dims=wts_init_shape, vals=shuffled_wts
    )
    new_tvis.append(wts_init_tvi)
    new_inits.append(wts_init_tensor)
    new_inputs.append(wts_init_name)

    attention_node_output = attention_node.output[0] + f".out_{pass_id}"
    llm_vision_attention = onnx.helper.make_node(
        "VAttention",
        inputs=new_inputs,
        outputs=[attention_node_output],
        domain=domain,
        name=attention_node.name,
    )
    new_nodes.append(llm_vision_attention)
    add_attribute(llm_vision_attention, "input_shape", [batch, num_heads, seq_len, head_size])
    add_attribute(llm_vision_attention, "in_dtypes", ["bfloat16", "uint8"])
    add_attribute(llm_vision_attention, "out_dtypes", ["bfloat16"])
    add_attribute(llm_vision_attention, "offload_npu", 1)
    if attention_bias_shape is not None:
        add_attribute(llm_vision_attention, "bias", 1)

    post_cast, post_cast_tvi = add_cast_bfloat16_to_dtype(
        attention_node_output,
        subgraph[-1].output[0],
        output_shape,
        domain,
        get_dtype(attention_node.output[0], extractor),
    )
    new_tvis.extend(post_cast_tvi)
    new_nodes.extend(post_cast)

    return new_nodes, new_inits, new_tvis


PATTERN = ["Attention([?,?,?,?],?)"]
REPLACEMENT = replacement
