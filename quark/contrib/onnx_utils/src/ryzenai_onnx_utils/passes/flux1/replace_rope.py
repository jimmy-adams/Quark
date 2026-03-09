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
    # Check if seq_len and batch_size are static (integers)
    is_static = isinstance(seq_len, int) and isinstance(batch_size, int)

    if is_static:
        # Static shape: create constant position_ids
        position_ids_data = np.arange(seq_len, dtype=np.int64).reshape(1, -1)
        position_ids_data = np.tile(position_ids_data, (batch_size, 1))
        position_ids = onnx.helper.make_tensor(
            "position_ids" + pass_id,
            onnx.TensorProto.INT64,
            position_ids_data.shape,
            position_ids_data.tobytes(),
            raw=True,
        )
        new_initializers.append(position_ids)
        position_ids_tvi = onnx.helper.make_tensor_value_info(
            "position_ids" + pass_id,
            onnx.TensorProto.INT64,
            position_ids_data.shape,
        )
        position_ids_name = "position_ids" + pass_id
        new_tvis.append(position_ids_tvi)
    else:
        # Dynamic shape: generate position_ids using ONNX operations
        input_tensor_name = subgraph[30].input[0]

        # Step 1: Get shape of input tensor
        shape_output = f"position_ids_shape_{pass_id}"
        shape_node = onnx.helper.make_node(
            "Shape",
            inputs=[input_tensor_name],
            outputs=[shape_output],
            name=f"position_ids_shape_{pass_id}",
        )
        shape_tvi = onnx.helper.make_tensor_value_info(
            shape_output,
            onnx.TensorProto.INT64,
            [4],  # [batch, seq_len, num_head, head_dim]
        )
        new_nodes.append(shape_node)
        new_tvis.append(shape_tvi)

        # Step 2: Gather seq_len (index 1)
        gather_indices = onnx.helper.make_tensor(
            f"position_ids_gather_idx_{pass_id}",
            onnx.TensorProto.INT64,
            [1],
            [1],  # Get seq_len at index 1
        )
        new_initializers.append(gather_indices)
        gather_output = f"position_ids_seq_len_{pass_id}"
        gather_node = onnx.helper.make_node(
            "Gather",
            inputs=[shape_output, gather_indices.name],
            outputs=[gather_output],
            name=f"position_ids_gather_{pass_id}",
            axis=0,
        )
        gather_tvi = onnx.helper.make_tensor_value_info(
            gather_output,
            onnx.TensorProto.INT64,
            [1],
        )
        new_nodes.append(gather_node)
        new_tvis.append(gather_tvi)

        # Step 3: Create constants for Range: start=0, delta=1
        start_const = onnx.helper.make_tensor(
            f"position_ids_start_{pass_id}",
            onnx.TensorProto.INT64,
            [],
            [0],
        )
        delta_const = onnx.helper.make_tensor(
            f"position_ids_delta_{pass_id}",
            onnx.TensorProto.INT64,
            [],
            [1],
        )
        new_initializers.extend([start_const, delta_const])

        # Step 4: Range(0, seq_len, 1) to generate [0, 1, 2, ..., seq_len-1]
        range_output = f"position_ids_range_{pass_id}"
        range_node = onnx.helper.make_node(
            "Range",
            inputs=[start_const.name, gather_output, delta_const.name],
            outputs=[range_output],
            name=f"position_ids_range_{pass_id}",
        )
        range_tvi = onnx.helper.make_tensor_value_info(
            range_output,
            onnx.TensorProto.INT64,
            None,  # Dynamic shape
        )
        new_nodes.append(range_node)
        new_tvis.append(range_tvi)

        # Step 5: Unsqueeze to add batch dimension: [seq_len] -> [1, seq_len]
        unsqueeze1_output = f"position_ids_unsqueeze1_{pass_id}"
        unsqueeze1_axes = onnx.helper.make_tensor(
            f"position_ids_unsqueeze1_axes_{pass_id}",
            onnx.TensorProto.INT64,
            [1],
            [0],
        )
        new_initializers.append(unsqueeze1_axes)
        unsqueeze1_node = onnx.helper.make_node(
            "Unsqueeze",
            inputs=[range_output, unsqueeze1_axes.name],
            outputs=[unsqueeze1_output],
            name=f"position_ids_unsqueeze1_{pass_id}",
        )
        unsqueeze1_tvi = onnx.helper.make_tensor_value_info(
            unsqueeze1_output,
            onnx.TensorProto.INT64,
            [1, seq_len],
        )
        new_nodes.append(unsqueeze1_node)
        new_tvis.append(unsqueeze1_tvi)

        # Step 6: Get batch_size (index 0) and create repeats [batch_size, 1] for Tile
        gather_batch_idx = onnx.helper.make_tensor(
            f"position_ids_gather_batch_idx_{pass_id}",
            onnx.TensorProto.INT64,
            [1],
            [0],  # Get batch_size at index 0
        )
        new_initializers.append(gather_batch_idx)
        gather_batch_output = f"position_ids_batch_size_{pass_id}"
        gather_batch_node = onnx.helper.make_node(
            "Gather",
            inputs=[shape_output, gather_batch_idx.name],
            outputs=[gather_batch_output],
            name=f"position_ids_gather_batch_{pass_id}",
            axis=0,
        )
        gather_batch_tvi = onnx.helper.make_tensor_value_info(
            gather_batch_output,
            onnx.TensorProto.INT64,
            [1],
        )
        new_nodes.append(gather_batch_node)
        new_tvis.append(gather_batch_tvi)

        # Create constant [1] and concat with gather_batch_output to get [batch_size, 1] for Tile repeats
        ones_const = onnx.helper.make_tensor(
            f"position_ids_ones_{pass_id}",
            onnx.TensorProto.INT64,
            [1],
            [1],
        )
        new_initializers.append(ones_const)

        # Concat gather_batch_output [1] and ones_const [1] to get [2] shape: [batch_size, 1]
        repeats_output = f"position_ids_repeats_{pass_id}"
        concat_repeats_node = onnx.helper.make_node(
            "Concat",
            inputs=[gather_batch_output, ones_const.name],
            outputs=[repeats_output],
            name=f"position_ids_concat_repeats_{pass_id}",
            axis=0,
        )
        repeats_tvi = onnx.helper.make_tensor_value_info(
            repeats_output,
            onnx.TensorProto.INT64,
            [2],  # [batch_size, 1]
        )
        new_nodes.append(concat_repeats_node)
        new_tvis.append(repeats_tvi)

        # Step 7: Tile to expand: [1, seq_len] -> [batch_size, seq_len]
        position_ids_name = f"position_ids_{pass_id}"
        tile_node = onnx.helper.make_node(
            "Tile",
            inputs=[unsqueeze1_output, repeats_output],
            outputs=[position_ids_name],
            name=f"position_ids_tile_{pass_id}",
        )
        position_ids_tvi = onnx.helper.make_tensor_value_info(
            position_ids_name,
            onnx.TensorProto.INT64,
            None,  # [batch_size, seq_len] - dynamic
        )
        new_nodes.append(tile_node)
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
        inputs=[subgraph[30].input[0], position_ids_name, cos_cache_name, sin_cache_name],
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
