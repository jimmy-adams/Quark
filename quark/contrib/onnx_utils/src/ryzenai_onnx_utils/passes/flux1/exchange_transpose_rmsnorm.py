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
    transpose, rms = subgraph
    new_nodes = []
    new_tvis = []
    new_inits = []

    input_shape = ryzenai_onnx_utils.matcher.get_shape(transpose.input[0], extractor)
    batch_size, seq_len, num_head, head_dim = input_shape

    new_rms_tvi = onnx.helper.make_tensor_value_info(
        rms.output[0] + "_nthp",
        ryzenai_onnx_utils.matcher.get_dtype(rms.output[0], extractor),
        [batch_size, seq_len, num_head, head_dim],
    )
    new_tvis.append(new_rms_tvi)
    new_rms = onnx.helper.make_node(
        "SimplifiedLayerNormalization",
        inputs=[transpose.input[0], rms.input[1]],
        outputs=[new_rms_tvi.name],
        name=rms.name + f"_out_{pass_id}",
    )
    new_nodes.append(new_rms)

    rms_reshape_3d, rms_reshape_3d_tvis, rms_reshape_3d_init = add_reshape(
        input_name=new_rms_tvi.name,
        shape_name=new_rms_tvi.name + "_shape_" + pass_id,
        output_name=new_rms_tvi.name + "_3d_" + pass_id,
        dtype=ryzenai_onnx_utils.matcher.get_dtype(transpose.output[0], extractor),
        in_shape=[batch_size, seq_len, num_head, head_dim],
        out_shape=[batch_size, seq_len, num_head * head_dim],
    )
    new_nodes.append(rms_reshape_3d)
    new_tvis.extend(rms_reshape_3d_tvis)
    new_inits.append(rms_reshape_3d_init)

    rms_reshape_4d, rms_reshape_4d_tvis, rms_reshape_4d_init = add_reshape(
        input_name=rms_reshape_3d.output[0],
        shape_name=rms_reshape_3d.output[0] + "_shape_" + pass_id,
        output_name=new_rms_tvi.name + "_4d_" + pass_id,
        dtype=ryzenai_onnx_utils.matcher.get_dtype(rms.output[0], extractor),
        in_shape=[batch_size, seq_len, num_head * head_dim],
        out_shape=[batch_size, seq_len, num_head, head_dim],
    )
    new_nodes.append(rms_reshape_4d)
    new_tvis.extend(rms_reshape_4d_tvis)
    new_inits.append(rms_reshape_4d_init)

    new_transpose, new_transpose_tvis = add_transpose(
        node_name=transpose.name + "_" + pass_id,
        input_name=rms_reshape_4d.output[0],
        output_name=rms.output[0],
        dtype=ryzenai_onnx_utils.matcher.get_dtype(transpose.output[0], extractor),
        shape_prev=[batch_size, seq_len, num_head, head_dim],
        shape_after=[batch_size, num_head, seq_len, head_dim],
        perm_vec=[0, 2, 1, 3],
    )
    new_nodes.append(new_transpose)
    new_tvis.extend(new_transpose_tvis)

    return new_nodes, new_inits, new_tvis


PATTERN = [
    [
        "Transpose([?], a0)",
        "SimplifiedLayerNormalization([a0,?],a1)",
    ]
]


REPLACEMENT = replacement
