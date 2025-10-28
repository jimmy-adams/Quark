# Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.

import numpy as np
import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.matcher import (
    add_attribute,
    copy_attributes,
    get_shape,
    get_shapes,
    set_attribute,
)
from ryzenai_onnx_utils.typing import PassOutputArgs
from ryzenai_onnx_utils.utils import float_numpy_to_bfloat_tensor


def is_supported_shape(op_namespace: str, input_shapes: list[tuple[int | str, ...]]) -> bool:
    supported_shapes = {
        "sd3": {
            # mmdit 512
            ((2, 1024, 1536), (2, 1, 1536), (2, 1024, 1536)),
            ((2, 1024, 1536), (2, 1, 1536), (2, 1, 1536)),
            # mmdit 1024
            ((2, 4096, 1536), (2, 1, 1536), (2, 1, 1536)),
            ((2, 4096, 1536), (2, 1, 1536), (2, 4096, 1536)),
        },
    }
    a_shape = tuple(input_shapes[0])
    b_shape = tuple(input_shapes[1])
    c_shape = tuple(input_shapes[2])
    return (a_shape, b_shape, c_shape) in supported_shapes[op_namespace]


def get_broadcast_type(
    extractor: onnx.utils.Extractor, node: onnx.NodeProto, output_shape: tuple[int | str, ...]
) -> bool:
    input_shapes = get_shapes(node.input, extractor)
    output_shape = get_shape(node.output[0], extractor)
    broadcast_num = 0
    for input_shape in input_shapes:
        if input_shape != output_shape:
            broadcast_num += 1
    return broadcast_num


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    # Disable for dynamic shape models handled elsewhere
    mul_add_node = subgraph[0]

    domain = params.get_domain("SDMulAdd")
    op_namespace = params.get_subgraph_op_namespace(subgraph)

    input_shapes = get_shapes(mul_add_node.input, extractor)
    if not is_supported_shape(op_namespace, input_shapes):
        return subgraph, [], None

    output_shape = get_shape(mul_add_node.output[0], extractor)

    tvis: list[onnx.ValueInfoProto] = []
    initializers: list[onnx.TensorProto] = []
    new_nodes: list[onnx.NodeProto] = []

    # 1) Cast BF16 -> BFP16 for each input using SDCastBf2Bfp (with per-input weights)
    bfp_inputs: list[str] = []
    bfp_input_dtypes: list[str] = []
    for index, input_name in enumerate(mul_add_node.input):
        input_shape = get_shape(input_name, extractor)
        if index != 0:
            bfp_inputs.append(input_name)
            bfp_input_dtypes.append("bfloat16")
            continue
        cast_bfp_wts = input_name + f"_bfp.wts{pass_id}"
        cast_wts_init = float_numpy_to_bfloat_tensor(np.zeros(64), cast_bfp_wts, True)
        initializers.append(cast_wts_init)
        cast_bfp_wts_tvi = onnx.helper.make_tensor_value_info(cast_bfp_wts, onnx.TensorProto.BFLOAT16, [64])
        tvis.append(cast_bfp_wts_tvi)
        bfp_output = input_name + f"_bfp.out{pass_id}"
        bfp_output_tvi = onnx.helper.make_tensor_value_info(bfp_output, onnx.TensorProto.UINT8, input_shape)
        tvis.append(bfp_output_tvi)
        bfp_inputs.append(bfp_output)
        bfp_input_dtypes.append("bfp16ebs8")
        pre_cast_bf2bfp = onnx.helper.make_node(
            "SDCastBf2Bfp",
            inputs=[input_name, cast_bfp_wts],
            outputs=[bfp_output],
            domain=domain,
            name=input_name + f"_SDCastBf2Bfp_{pass_id}",
        )
        add_attribute(pre_cast_bf2bfp, "input_shape", input_shape)
        add_attribute(pre_cast_bf2bfp, "output_shape", input_shape)
        add_attribute(pre_cast_bf2bfp, "in_dtypes", ["bfloat16"])
        add_attribute(pre_cast_bf2bfp, "out_dtypes", ["bfp16ebs8"])
        new_nodes.append(pre_cast_bf2bfp)

    # 2) BFP16 SDMulAdd
    broadcast_type = get_broadcast_type(extractor, mul_add_node, output_shape)
    sd_output_name = mul_add_node.output[0] + f"_bfp.out{pass_id}" if broadcast_type == 2 else mul_add_node.output[0]
    sd_output_dtype = onnx.TensorProto.UINT8 if broadcast_type == 2 else onnx.TensorProto.BFLOAT16
    sd_output_tvi = onnx.helper.make_tensor_value_info(sd_output_name, sd_output_dtype, output_shape)
    tvis.append(sd_output_tvi)
    if broadcast_type == 1:
        sd_mul_add_node = onnx.helper.make_node(
            "SDMulAdd_bfpbfbf",
            inputs=bfp_inputs,
            outputs=[sd_output_name],
            domain=domain,
            name=mul_add_node.name,
        )
    else:
        sd_mul_add_node = onnx.helper.make_node(
            "SDMulAdd_bfp",
            inputs=bfp_inputs,
            outputs=[sd_output_name],
            domain=domain,
            name=mul_add_node.name,
        )
    # Shape attributes (consistent with SDMulAdd)
    # DType attributes for BFP path
    copy_attributes(mul_add_node, sd_mul_add_node)
    set_attribute(sd_mul_add_node, "in_dtypes", bfp_input_dtypes)
    if broadcast_type == 2:
        set_attribute(sd_mul_add_node, "out_dtypes", ["bfp16ebs8"])
    else:
        set_attribute(sd_mul_add_node, "out_dtypes", ["bfloat16"])
    new_nodes.append(sd_mul_add_node)

    # 3) Cast BFP16 -> BF16 using SDCastBfp2Bf, reuse first cast weight tensor
    if broadcast_type == 2:
        cast_bfp_wts = sd_output_name + f"_bfp.wts{pass_id}"
        cast_wts_init = float_numpy_to_bfloat_tensor(np.zeros(64), cast_bfp_wts, True)
        post_cast_bfp2bf = onnx.helper.make_node(
            "SDCastBfp2Bf",
            inputs=[sd_output_name, cast_bfp_wts],
            outputs=mul_add_node.output,
            domain=domain,
            name=mul_add_node.name + f"_SDCastBfp2Bf_{pass_id}",
        )
        add_attribute(post_cast_bfp2bf, "input_shape", output_shape)
        add_attribute(post_cast_bfp2bf, "output_shape", output_shape)
        add_attribute(post_cast_bfp2bf, "in_dtypes", ["bfp16ebs8"])
        add_attribute(post_cast_bfp2bf, "out_dtypes", ["bfloat16"])
        new_nodes.append(post_cast_bfp2bf)
        initializers.append(cast_wts_init)

    return new_nodes, initializers, tvis


PATTERN = ["SDMulAdd([?,?,?], ?)"]
REPLACEMENT = replacement
