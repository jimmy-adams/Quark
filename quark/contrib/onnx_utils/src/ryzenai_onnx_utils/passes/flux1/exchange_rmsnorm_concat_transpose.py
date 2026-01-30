import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.transform.reshape import add_reshape
from ryzenai_onnx_utils.transform.transpose import add_transpose
from ryzenai_onnx_utils.typing import PassOutputArgs


def is_supported_transpose(extractor: onnx.utils.Extractor, transpose: onnx.NodeProto) -> bool:
    perm = onnx.helper.get_node_attr_value(transpose, "perm")
    return perm == [0, 2, 1, 3]


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    concat, transpose0, cast, transpose1, mul, transpose2 = subgraph
    new_nodes = []
    new_tvis = []
    new_inits = []

    rms0_output_shape = ryzenai_onnx_utils.matcher.get_shape(concat.input[0], extractor)
    rms1_output_shape = ryzenai_onnx_utils.matcher.get_shape(concat.input[1], extractor)
    batch_size, seq0_len, num_head, head_dim = rms0_output_shape
    _, seq1_len, _, _ = rms1_output_shape

    rms0_reshape_3d_tvi = onnx.helper.make_tensor_value_info(
        concat.input[0] + "_3d",
        ryzenai_onnx_utils.matcher.get_dtype(concat.input[0], extractor),
        [batch_size, seq0_len, num_head * head_dim],
    )
    new_tvis.append(rms0_reshape_3d_tvi)
    rms1_reshape_3d_tvi = onnx.helper.make_tensor_value_info(
        concat.input[1] + "_3d",
        ryzenai_onnx_utils.matcher.get_dtype(concat.input[1], extractor),
        [batch_size, seq1_len, num_head * head_dim],
    )
    new_tvis.append(rms1_reshape_3d_tvi)
    rms0_reshape_3d, rms0_reshape_3d_tvis, rms0_reshape_3d_init = add_reshape(
        input_name=concat.input[0],
        shape_name=concat.input[0] + "_shape_" + pass_id,
        output_name=rms0_reshape_3d_tvi.name,
        dtype=ryzenai_onnx_utils.matcher.get_dtype(concat.input[0], extractor),
        in_shape=rms0_output_shape,
        out_shape=[batch_size, seq0_len, num_head * head_dim],
    )
    new_nodes.append(rms0_reshape_3d)
    new_tvis.extend(rms0_reshape_3d_tvis)
    new_inits.append(rms0_reshape_3d_init)
    rms1_reshape_3d, rms1_reshape_3d_tvis, rms1_reshape_3d_init = add_reshape(
        input_name=concat.input[1],
        shape_name=concat.input[1] + "_shape_" + pass_id,
        output_name=rms1_reshape_3d_tvi.name,
        dtype=ryzenai_onnx_utils.matcher.get_dtype(concat.input[1], extractor),
        in_shape=rms1_output_shape,
        out_shape=[batch_size, seq1_len, num_head * head_dim],
    )
    new_nodes.append(rms1_reshape_3d)
    new_tvis.extend(rms1_reshape_3d_tvis)
    new_inits.append(rms1_reshape_3d_init)

    concat_out_shape = [batch_size, seq0_len + seq1_len, num_head * head_dim]
    concat_3d_tvi = onnx.helper.make_tensor_value_info(
        concat.output[0] + "_3d",
        ryzenai_onnx_utils.matcher.get_dtype(concat.output[0], extractor),
        concat_out_shape,
    )
    new_tvis.append(concat_3d_tvi)
    new_concat = onnx.helper.make_node(
        "Concat",
        inputs=[rms0_reshape_3d.output[0], rms1_reshape_3d.output[0]],
        outputs=[concat_3d_tvi.name],
        name=concat.name + f"_out_{pass_id}",
        axis=1,
    )
    new_nodes.append(new_concat)

    new_reshape4d, new_reshape4d_tvis, new_reshape4d_init = add_reshape(
        input_name=concat_3d_tvi.name,
        shape_name=concat_3d_tvi.name + "_shape_" + pass_id,
        output_name=concat.output[0] + "_4d",
        dtype=ryzenai_onnx_utils.matcher.get_dtype(concat.output[0], extractor),
        in_shape=concat_out_shape,
        out_shape=[batch_size, seq0_len + seq1_len, num_head, head_dim],
    )
    new_nodes.append(new_reshape4d)
    new_tvis.extend(new_reshape4d_tvis)
    new_inits.append(new_reshape4d_init)

    new_transpose, new_transpose_tvis = add_transpose(
        node_name=concat.name + "_" + pass_id,
        input_name=new_reshape4d.output[0],
        output_name=transpose0.output[0],
        dtype=ryzenai_onnx_utils.matcher.get_dtype(transpose0.output[0], extractor),
        shape_prev=[batch_size, seq0_len + seq1_len, num_head, head_dim],
        shape_after=ryzenai_onnx_utils.matcher.get_shape(transpose0.output[0], extractor),
        perm_vec=[0, 2, 1, 3],
    )
    new_nodes.append(new_transpose)
    new_tvis.extend(new_transpose_tvis)

    new_cast_tvi = onnx.helper.make_tensor_value_info(
        cast.output[0],
        ryzenai_onnx_utils.matcher.get_dtype(cast.output[0], extractor),
        [batch_size, num_head, seq0_len + seq1_len, head_dim],
    )
    new_tvis.append(new_cast_tvi)
    new_cast = onnx.helper.make_node(
        "Cast",
        inputs=[new_transpose.output[0]],
        outputs=[new_cast_tvi.name],
        name=cast.name + f"_out_{pass_id}",
        to=ryzenai_onnx_utils.matcher.get_dtype(cast.output[0], extractor),
    )
    new_nodes.append(new_cast)

    new_mul = onnx.helper.make_node(
        "Mul",
        inputs=[new_cast.output[0], transpose1.input[0]],
        outputs=[transpose2.output[0]],
        name=mul.name + f"_out_{pass_id}",
    )
    new_nodes.append(new_mul)

    new_nodes.append(transpose1)
    return new_nodes, new_inits, new_tvis


PATTERN = [
    [
        "Concat([?,?], a2)",
        "Transpose([a2], a3)",
        "Cast([a2], a4)",
        "Transpose([?], a5)",
        "Mul([a4,a5], a6)",
        "Transpose([a6], a7)",
    ]
]


REPLACEMENT = replacement
