# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

import numpy as np
import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.matcher import find_nodes_by_input, find_nodes_by_output, get_dtype
from ryzenai_onnx_utils.transform.reshape import add_reshape
from ryzenai_onnx_utils.transform.transpose import add_transpose
from ryzenai_onnx_utils.typing import PassOutputArgs


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    # print(subgraph)
    new_nodes = subgraph[0:30]
    new_tvis = []
    new_initializers = []

    # sin concat
    old_concat_node = subgraph[12]
    old_concat_ofm_shape = list(ryzenai_onnx_utils.matcher.get_shape(old_concat_node.output[0], extractor))
    new_sin_concat_ofm_shape = old_concat_ofm_shape[:-1] + [old_concat_ofm_shape[-1] // 2]
    sin_concat_dtype = get_dtype(old_concat_node.output[0], extractor)
    sin_cache_name = ""
    if len(find_nodes_by_output("sin_concat", extractor.graph)) == 0:
        new_sin_concat_tvi = onnx.helper.make_tensor_value_info(
            "sin_concat",
            sin_concat_dtype,
            new_sin_concat_ofm_shape,
        )
        new_sin_concat = onnx.helper.make_node(
            "Concat",
            inputs=[subgraph[0].output[0], subgraph[1].output[0], subgraph[2].output[0]],
            outputs=[new_sin_concat_tvi.name],
            name="sin_concat",
            axis=-1,
        )
        new_tvis.append(new_sin_concat_tvi)
        new_nodes.append(new_sin_concat)
    else:
        new_sin_concat = find_nodes_by_output("sin_concat", extractor.graph)[0]
    sin_cache_name = new_sin_concat.output[0]
    if sin_concat_dtype != get_dtype(subgraph[30].input[0], extractor):
        # create the output tensor value info
        new_sin_concat_cast_tvi = onnx.helper.make_tensor_value_info(
            "sin_concat_cast" + pass_id,
            get_dtype(subgraph[30].input[0], extractor),
            new_sin_concat_ofm_shape,
        )
        new_sin_concat_cast = onnx.helper.make_node(
            "Cast",
            inputs=[new_sin_concat.output[0]],
            outputs=[new_sin_concat_cast_tvi.name],
            name="sin_concat_cast" + pass_id,
            to=get_dtype(subgraph[30].input[0], extractor),
        )
        sin_cache_name = new_sin_concat_cast_tvi.name
        new_nodes.append(new_sin_concat_cast)
        new_tvis.append(new_sin_concat_cast_tvi)

    # cos concat
    old_concat_node = subgraph[27]
    old_concat_ofm_shape = list(ryzenai_onnx_utils.matcher.get_shape(old_concat_node.output[0], extractor))
    new_cos_concat_ofm_shape = old_concat_ofm_shape[:-1] + [old_concat_ofm_shape[-1] // 2]
    cos_concat_dtype = get_dtype(old_concat_node.output[0], extractor)
    if len(find_nodes_by_output("cos_concat", extractor.graph)) == 0:
        new_cos_concat_tvi = onnx.helper.make_tensor_value_info(
            "cos_concat",
            cos_concat_dtype,
            new_cos_concat_ofm_shape,
        )
        new_cos_concat = onnx.helper.make_node(
            "Concat",
            inputs=[subgraph[15].output[0], subgraph[16].output[0], subgraph[17].output[0]],
            outputs=[new_cos_concat_tvi.name],
            name="cos_concat",
            axis=-1,
        )
        new_tvis.append(new_cos_concat_tvi)
        new_nodes.append(new_cos_concat)

    else:
        new_cos_concat = find_nodes_by_output("cos_concat", extractor.graph)[0]
    cos_cache_name = new_cos_concat.output[0]
    if cos_concat_dtype != get_dtype(subgraph[30].input[0], extractor):
        new_cos_concat_cast_tvi = onnx.helper.make_tensor_value_info(
            "cos_concat_cast" + pass_id,
            get_dtype(subgraph[30].input[0], extractor),
            new_cos_concat_ofm_shape,
        )
        new_cos_concat_cast = onnx.helper.make_node(
            "Cast",
            inputs=[new_cos_concat.output[0]],
            outputs=[new_cos_concat_cast_tvi.name],
            name="cos_concat_cast" + pass_id,
            to=get_dtype(subgraph[30].input[0], extractor),
        )
        cos_cache_name = new_cos_concat_cast_tvi.name
        new_nodes.append(new_cos_concat_cast)
        new_tvis.append(new_cos_concat_cast_tvi)
    # batch, num_heads, sequence_length, head_size
    input_shape = ryzenai_onnx_utils.matcher.get_shape(subgraph[30].output[0], extractor)
    batch_size, seq_len, num_head, head_dim = input_shape

    position_ids_data = np.arange(seq_len, dtype=np.int64).reshape(1, -1)
    position_ids_data = np.tile(position_ids_data, (batch_size, 1))
    position_ids = onnx.helper.make_tensor(
        "position_ids",
        onnx.TensorProto.INT64,
        position_ids_data.shape,
        position_ids_data.tobytes(),
        raw=True,
    )
    new_initializers.append(position_ids)

    position_ids_tvi = onnx.helper.make_tensor_value_info(
        "position_ids",
        onnx.TensorProto.INT64,
        position_ids_data.shape,
    )
    new_tvis.append(position_ids_tvi)

    rope_node_name = subgraph[36].name + "_rope"
    rope_tvi = onnx.helper.make_tensor_value_info(
        subgraph[36].output[0] + "_3d",
        get_dtype(subgraph[36].output[0], extractor),
        [batch_size, seq_len, num_head * head_dim],
    )
    new_tvis.append(rope_tvi)
    new_rope = onnx.helper.make_node(
        "RotaryEmbedding",
        inputs=[subgraph[30].input[0], "position_ids", cos_cache_name, sin_cache_name],
        outputs=[rope_tvi.name],
        name="rotary_embedding" + f"_out_{pass_id}",
        domain="com.microsoft",
        num_heads=num_head,
        interleaved=1,
        rotary_embedding_dim=head_dim,
    )
    new_nodes.append(new_rope)

    new_reshape, new_reshape_tvis, new_reshape_init = add_reshape(
        input_name=rope_tvi.name,
        shape_name=rope_tvi.name + "_shape_" + pass_id,
        output_name=rope_tvi.name + "_4d_" + pass_id,
        dtype=get_dtype(subgraph[-1].output[0], extractor),
        in_shape=[batch_size, seq_len, num_head * head_dim],
        out_shape=[batch_size, seq_len, num_head, head_dim],
    )
    new_nodes.append(new_reshape)
    new_tvis.extend(new_reshape_tvis)
    new_initializers.append(new_reshape_init)

    last_cast_node = subgraph[-1]
    last_cast_fanout = find_nodes_by_input(last_cast_node.output[0], extractor.graph)
    if len(last_cast_fanout) == 1 and last_cast_fanout[0].op_type == "Transpose":
        fanout_transpose = last_cast_fanout[0]
        ryzenai_onnx_utils.matcher.set_attribute(fanout_transpose, "perm", [0, 2, 3, 1])
        fanout_transpose.input[0] = new_reshape.output[0]
    else:
        new_transpose, new_transpose_tvis = add_transpose(
            node_name=rope_node_name + "_trans_head" + pass_id,
            input_name=new_reshape.output[0],
            output_name=subgraph[-1].output[0],
            dtype=get_dtype(subgraph[-1].output[0], extractor),
            shape_prev=[batch_size, seq_len, num_head, head_dim],
            shape_after=[batch_size, num_head, seq_len, head_dim],
            perm_vec=[0, 2, 1, 3],
        )
        new_nodes.append(new_transpose)
        new_tvis.extend(new_transpose_tvis)
    return new_nodes, new_initializers, new_tvis


PATTERN = [
    "Sin([?], s0)",  # 0
    "Sin([?], s1)",  # 1
    "Sin([?], s2)",  # 2
    "Unsqueeze([s0, ?], s3)",  # 3
    "Unsqueeze([s1, ?], s4)",  # 4
    "Unsqueeze([s2, ?], s5)",  # 5
    "Tile([s3, ?], s6)",  # 6
    "Tile([s4, ?], s7)",  # 7
    "Tile([s5, ?], s8)",  # 8
    "Flatten([s6], s9)",  # 9
    "Flatten([s7], s10)",  # 10
    "Flatten([s8], s11)",  # 11
    "Concat([s9, s10, s11], s12)",  # 12
    "Unsqueeze([s12], s13)",  # 13
    "Unsqueeze([s13], s14)",  # 14
    "Cos([?], c0)",  # 15
    "Cos([?], c1)",  # 16
    "Cos([?], c2)",  # 17
    "Unsqueeze([c0, ?], c3)",  # 18
    "Unsqueeze([c1, ?], c4)",  # 19
    "Unsqueeze([c2, ?], c5)",  # 20
    "Tile([c3, ?], c6)",  # 21
    "Tile([c4, ?], c7)",  # 22
    "Tile([c5, ?], c8)",  # 23
    "Flatten([c6], c9)",  # 24
    "Flatten([c7], c10)",  # 25
    "Flatten([c8], c11)",  # 26
    "Concat([c9, c10, c11], c12)",  # 27
    "Unsqueeze([c12], c13)",  # 28
    "Unsqueeze([c13], c14)",  # 29
    "Reshape([?, ?], a0)",  # 30
    "Transpose([a0], a1)",  # 31
    "Reshape([a1, ?], a2)",  # 32
    "Split([a2, ?], [a3, a4])",  # 33
    "Squeeze([a3, ?], a5)",  # 34
    "Squeeze([a4, ?], a6)",  # 35
    "Neg([a6], a7)",  # 36
    "Unsqueeze([a5], a8)",  # 37
    "Unsqueeze([a7], a9)",  # 38
    "Concat([a9, a8], a10)",  # 39
    "Reshape([a10, ?], a11)",  # 40
    "Cast([a11], a12)",  # 41
    "Mul([a12, s14], a13)",  # 42
    "Cast([a1], a14)",  # 43
    "Mul([a14, c14], a15)",  # 44
    "Add([a15, a13], a16)",  # 45
    "Cast([a16], a17)",  # 46
]


REPLACEMENT = replacement
