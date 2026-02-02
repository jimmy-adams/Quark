# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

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
    trans0, rms0, trans1, rms1, concat = subgraph
    if not is_supported_transpose(extractor, trans0) or not is_supported_transpose(extractor, trans1):
        return subgraph, [], None
    new_nodes = []
    new_tvis = []
    new_inits = []

    new_rms0_tvi = onnx.helper.make_tensor_value_info(
        rms0.output[0] + "_nthp",
        ryzenai_onnx_utils.matcher.get_dtype(trans0.input[0], extractor),
        ryzenai_onnx_utils.matcher.get_shape(trans0.input[0], extractor),
    )
    new_tvis.append(new_rms0_tvi)

    new_rms1_tvi = onnx.helper.make_tensor_value_info(
        rms1.output[0] + "_nthp",
        ryzenai_onnx_utils.matcher.get_dtype(trans1.input[0], extractor),
        ryzenai_onnx_utils.matcher.get_shape(trans1.input[0], extractor),
    )
    new_tvis.append(new_rms1_tvi)

    new_rms0 = onnx.helper.make_node(
        "SimplifiedLayerNormalization",
        inputs=[trans0.input[0], rms0.input[1]],
        outputs=[new_rms0_tvi.name],
        name=rms0.name + "_nthp",
        # domain = "com.microsoft",
    )
    ryzenai_onnx_utils.matcher.copy_attributes(rms0, new_rms0)
    new_nodes.append(new_rms0)

    new_rms1 = onnx.helper.make_node(
        "SimplifiedLayerNormalization",
        inputs=[trans1.input[0], rms1.input[1]],
        outputs=[new_rms1_tvi.name],
        name=rms1.name + "_nthp",
        # domain = "com.microsoft",
    )
    ryzenai_onnx_utils.matcher.copy_attributes(rms1, new_rms1)
    new_nodes.append(new_rms1)

    rms0_output_shape = ryzenai_onnx_utils.matcher.get_shape(trans0.input[0], extractor)
    new_reshape0, new_reshape0_tvis, new_reshape0_init = add_reshape(
        input_name=new_rms0.output[0],
        shape_name=new_rms0.output[0] + "_shape_" + pass_id,
        output_name=new_rms0.output[0] + "_3d_" + pass_id,
        dtype=ryzenai_onnx_utils.matcher.get_dtype(trans0.input[0], extractor),
        in_shape=ryzenai_onnx_utils.matcher.get_shape(trans0.input[0], extractor),
        out_shape=[rms0_output_shape[0], rms0_output_shape[1], rms0_output_shape[2] * rms0_output_shape[3]],
    )
    new_nodes.append(new_reshape0)
    new_tvis.extend(new_reshape0_tvis)
    new_inits.append(new_reshape0_init)

    rms1_output_shape = ryzenai_onnx_utils.matcher.get_shape(trans1.input[0], extractor)
    new_reshape1, new_reshape1_tvis, new_reshape1_init = add_reshape(
        input_name=new_rms1.output[0],
        shape_name=new_rms1.output[0] + "_shape_" + pass_id,
        output_name=new_rms1.output[0] + "_3d_" + pass_id,
        dtype=ryzenai_onnx_utils.matcher.get_dtype(trans1.input[0], extractor),
        in_shape=ryzenai_onnx_utils.matcher.get_shape(trans1.input[0], extractor),
        out_shape=[rms1_output_shape[0], rms1_output_shape[1], rms1_output_shape[2] * rms1_output_shape[3]],
    )
    new_nodes.append(new_reshape1)
    new_tvis.extend(new_reshape1_tvis)
    new_inits.append(new_reshape1_init)

    new_concat_tvi = onnx.helper.make_tensor_value_info(
        concat.output[0] + "_3d",
        ryzenai_onnx_utils.matcher.get_dtype(concat.output[0], extractor),
        [
            rms0_output_shape[0],
            rms0_output_shape[1] + rms1_output_shape[1],
            rms0_output_shape[2] * rms0_output_shape[3],
        ],
    )
    new_tvis.append(new_concat_tvi)
    new_concat = onnx.helper.make_node(
        "Concat",
        inputs=[new_reshape0.output[0], new_reshape1.output[0]],
        outputs=[new_concat_tvi.name],
        name=concat.name + "_3d",
        axis=1,
    )
    new_nodes.append(new_concat)

    new_reshape2, new_reshape2_tvis, new_reshape2_init = add_reshape(
        input_name=new_concat.output[0],
        shape_name=new_concat.output[0] + "_shape_" + pass_id,
        output_name=new_concat.output[0] + "_4d_" + pass_id,
        dtype=ryzenai_onnx_utils.matcher.get_dtype(concat.output[0], extractor),
        in_shape=[
            rms0_output_shape[0],
            (rms0_output_shape[1] + rms1_output_shape[1]),
            rms0_output_shape[2] * rms0_output_shape[3],
        ],
        out_shape=[
            rms0_output_shape[0],
            rms0_output_shape[1] + rms1_output_shape[1],
            rms0_output_shape[2],
            rms0_output_shape[3],
        ],
    )
    new_nodes.append(new_reshape2)
    new_tvis.extend(new_reshape2_tvis)
    new_inits.append(new_reshape2_init)

    new_transpose, new_transpose_tvis = add_transpose(
        node_name=concat.name + "_" + pass_id,
        input_name=new_reshape2.output[0],
        output_name=concat.output[0],
        dtype=ryzenai_onnx_utils.matcher.get_dtype(concat.output[0], extractor),
        shape_prev=[
            rms0_output_shape[0],
            (rms0_output_shape[1] + rms1_output_shape[1]),
            rms0_output_shape[2],
            rms0_output_shape[3],
        ],
        shape_after=ryzenai_onnx_utils.matcher.get_shape(concat.output[0], extractor),
        perm_vec=[0, 2, 1, 3],
    )
    # ryzenai_onnx_utils.matcher.copy_attributes(trans, new_transpose)
    new_nodes.append(new_transpose)
    new_tvis.extend(new_transpose_tvis)
    return new_nodes, new_inits, new_tvis


PATTERN = [
    [
        "Transpose([?], a0)",
        "SimplifiedLayerNormalization([a0,?],a1)",
        "Transpose([?], b0)",
        "SimplifiedLayerNormalization([b0,?],b1)",
        "Concat([a1,b1], c0)",
    ]
]


REPLACEMENT = replacement
