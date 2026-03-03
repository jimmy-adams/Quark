# Copyright (C) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.


import numpy as np
import onnx

import ryzenai_onnx_utils.matcher
import ryzenai_onnx_utils.pattern_generator
from ryzenai_onnx_utils.matcher import copy_attributes, get_shape, get_shapes
from ryzenai_onnx_utils.partitioner import get_dynamic_shape_candidate
from ryzenai_onnx_utils.passes.sd15.conv_to_sd_conv2d import in_conv_black_list
from ryzenai_onnx_utils.transform.transpose import add_transpose
from ryzenai_onnx_utils.typing import PassOutputArgs


def is_ic_needs_padding(
    transpose: onnx.NodeProto,
    conv: onnx.NodeProto,
    extractor: onnx.utils.Extractor,
    params: ryzenai_onnx_utils.ReplaceParams,
    op_namespace: str,
) -> bool:
    permute = onnx.helper.get_node_attr_value(transpose, "perm")
    if permute != [0, 2, 3, 1]:
        return False

    input_shape, weight_shape = get_shapes(conv.input, extractor)[:2]
    output_shape = get_shape(conv.output[0], extractor)
    ic = input_shape[-1]
    candidates = get_dynamic_shape_candidate([input_shape, weight_shape, output_shape], params.attributes)

    for shape_group in candidates:
        input_shape, weight_shape, output_shape = shape_group
        if in_conv_black_list(op_namespace, input_shape, weight_shape, output_shape):
            return False

    return ic != 4 and ic % 8 != 0


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    (transpose, conv) = subgraph
    op_namespace = params.get_subgraph_op_namespace(subgraph)
    # assert len(conv.input) == 3
    if not is_ic_needs_padding(transpose, conv, extractor, params, op_namespace):
        return subgraph, [], None
    N, C, H, W = ryzenai_onnx_utils.matcher.get_shape(transpose.input[0], extractor)
    dtype = ryzenai_onnx_utils.matcher.get_dtype(transpose.input[0], extractor)
    aligned_number = 8
    padded_ic = 4 if C < 4 else (C + aligned_number - 1) // aligned_number * aligned_number
    tvis = []
    input_padded_ic_tvi = onnx.helper.make_tensor_value_info(
        transpose.input[0] + f"_ic{padded_ic}", dtype, [N, padded_ic, H, W]
    )
    tvis.append(input_padded_ic_tvi)
    pad_pads_tensor = onnx.helper.make_tensor(
        transpose.input[0] + "_pads",
        onnx.TensorProto.INT64,
        [8],
        [0, 0, 0, 0, 0, padded_ic - C, 0, 0],
    )
    pad_value_tensor = onnx.helper.make_tensor(
        transpose.input[0] + "_value",
        dtype,
        [],
        [0.0],
    )
    pad_node = onnx.helper.make_node(
        "Pad",
        inputs=[transpose.input[0], pad_pads_tensor.name, pad_value_tensor.name],
        outputs=[input_padded_ic_tvi.name],
        mode="constant",
    )

    padded_ic_transpose_tvi = onnx.helper.make_tensor_value_info(transpose.output[0], dtype, [N, H, W, padded_ic])
    transpose_padded_ic_node, transpose_tvis = add_transpose(
        transpose.name + f"_ic{padded_ic}",
        pad_node.output[0],
        padded_ic_transpose_tvi.name,
        dtype,
        [N, padded_ic, H, W],
        [N, H, W, padded_ic],
        [0, 2, 3, 1],
    )
    tvis.extend(transpose_tvis)

    wts_data = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(conv.input[1], extractor)
    wts_data_padded_ic = np.pad(
        wts_data,
        ((0, 0), (0, 0), (0, 0), (0, padded_ic - C)),
        mode="constant",
        constant_values=0,
    )
    wts_shape = wts_data.shape
    wts_padded_ic_shape = list(wts_shape)
    wts_padded_ic_shape[-1] = padded_ic
    wts_padded_ic_tensor = onnx.helper.make_tensor(
        conv.input[1],
        ryzenai_onnx_utils.matcher.get_dtype(conv.input[1], extractor),
        wts_data_padded_ic.shape,
        wts_data_padded_ic.tobytes(),
        True,
    )
    conv_input = [transpose_padded_ic_node.output[0], wts_padded_ic_tensor.name]
    if len(conv.input) == 3:
        conv_input.append(conv.input[2])
    conv_node = onnx.helper.make_node(
        conv.op_type,
        inputs=conv_input,
        outputs=conv.output,
        name=conv.name,
        domain="com.microsoft",
    )
    copy_attributes(conv, conv_node)
    return (
        [pad_node, transpose_padded_ic_node, conv_node],
        [pad_pads_tensor, pad_value_tensor, wts_padded_ic_tensor],
        transpose_tvis,
    )


PATTERN = ["Transpose([?], a0)", "NhwcConv([a0,?,?], ?)"]
REPLACEMENT = replacement
