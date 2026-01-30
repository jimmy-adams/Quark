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
    rms, transpose0, cast, transpose1, mul, transpose2 = subgraph
    new_nodes = [rms, transpose1]
    new_tvis = []
    new_inits = []

    rms_output_shape = ryzenai_onnx_utils.matcher.get_shape(rms.output[0], extractor)
    batch_size, seq_len, num_head, head_dim = rms_output_shape

    rms_reshape_3d, rms_reshape_3d_tvis, rms_reshape_3d_init = add_reshape(
        input_name=rms.output[0],
        shape_name=rms.output[0] + "_shape_" + pass_id,
        output_name=rms.output[0] + "_3d_" + pass_id,
        dtype=ryzenai_onnx_utils.matcher.get_dtype(rms.output[0], extractor),
        in_shape=rms_output_shape,
        out_shape=[batch_size, seq_len, num_head * head_dim],
    )
    new_nodes.append(rms_reshape_3d)
    new_tvis.extend(rms_reshape_3d_tvis)
    new_inits.append(rms_reshape_3d_init)

    new_reshape4d, new_reshape4d_tvis, new_reshape4d_init = add_reshape(
        input_name=rms_reshape_3d.output[0],
        shape_name=rms_reshape_3d.output[0] + "_shape_" + pass_id,
        output_name=rms.output[0] + "_4d_" + pass_id,
        dtype=ryzenai_onnx_utils.matcher.get_dtype(rms.output[0], extractor),
        in_shape=[batch_size, seq_len, num_head * head_dim],
        out_shape=[batch_size, seq_len, num_head, head_dim],
    )
    new_nodes.append(new_reshape4d)
    new_tvis.extend(new_reshape4d_tvis)
    new_inits.append(new_reshape4d_init)

    new_transpose, new_transpose_tvis = add_transpose(
        node_name=transpose0.name + "_" + pass_id,
        input_name=new_reshape4d.output[0],
        output_name=transpose0.output[0],
        dtype=ryzenai_onnx_utils.matcher.get_dtype(transpose0.output[0], extractor),
        shape_prev=[batch_size, seq_len, num_head, head_dim],
        shape_after=ryzenai_onnx_utils.matcher.get_shape(transpose0.output[0], extractor),
        perm_vec=[0, 2, 1, 3],
    )
    new_nodes.append(new_transpose)
    new_tvis.extend(new_transpose_tvis)

    new_cast = onnx.helper.make_node(
        "Cast",
        inputs=[new_transpose.output[0]],
        outputs=[cast.output[0]],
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
        "SimplifiedLayerNormalization([?],a2)",
        "Transpose([a2], a3)",
        "Cast([a2], a4)",
        "Transpose([?], a5)",
        "Mul([a4,a5], a6)",
        "Transpose([a6], a7)",
    ]
]


REPLACEMENT = replacement
