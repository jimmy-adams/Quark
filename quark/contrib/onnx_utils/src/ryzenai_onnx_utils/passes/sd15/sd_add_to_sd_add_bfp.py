# Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.

from functools import reduce
from operator import mul

import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.matcher import (
    copy_attributes,
    get_shape,
    get_shapes,
    set_attribute,
)
from ryzenai_onnx_utils.transform.cast import add_sd_cast_bf16_to_bfp, add_sd_cast_bfp_to_bf16
from ryzenai_onnx_utils.typing import PassOutputArgs


def is_supported_shape(op_namespace: str, input_shapes: list[tuple[int | str, ...]]) -> bool:
    supported_shapes = {
        "sd15": {
            ((2, 1024, 640), (2, 1024, 640)),
            ((2, 16, 16, 1280), (2, 16, 16, 1280)),
            ((2, 16, 16, 1280), (2, 1, 1, 1280)),
            ((2, 256, 1280), (2, 256, 1280)),
            ((2, 32, 32, 640), (2, 32, 32, 640)),
            ((2, 32, 32, 640), (2, 1, 1, 640)),
            ((2, 4096, 320), (2, 4096, 320)),
            ((2, 64, 1280), (2, 64, 1280)),
            ((2, 64, 64, 320), (2, 64, 64, 320)),
            ((2, 64, 64, 320), (2, 1, 1, 320)),
            ((2, 8, 8, 1280), (2, 8, 8, 1280)),
            ((2, 8, 8, 1280), (2, 1, 1, 1280)),
        },
    }
    return (input_shapes[0], input_shapes[1]) in supported_shapes[op_namespace]


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    # Disable for dynamic shape models handled elsewhere
    add_node = subgraph[0]
    domain = params.get_domain("SDAdd")
    op_namespace = params.get_subgraph_op_namespace(subgraph)
    input_shapes = get_shapes(add_node.input, extractor)
    if not is_supported_shape(op_namespace, input_shapes):
        return subgraph, [], None

    tvis: list[onnx.ValueInfoProto] = []
    initializers: list[onnx.TensorProto] = []
    new_nodes: list[onnx.NodeProto] = []

    # 1) Cast BF16 -> BFP16 for each input using SDCastBf2Bfp (with per-input weights)
    bfp_inputs: list[str] = []
    bfp_in_dtypes: list[str] = []
    output_shape = get_shape(add_node.output[0], extractor)
    for input_name in add_node.input:
        input_shape = get_shape(input_name, extractor)
        if reduce(mul, input_shape, 1) != reduce(mul, output_shape, 1):
            bfp_inputs.append(input_name)
            bfp_in_dtypes.append("bfloat16")
            continue
        input_shape = get_shape(input_name, extractor)
        bfp_output_name = input_name + f"_bfp.out{pass_id}"
        bfp_inputs.append(bfp_output_name)
        bfp_in_dtypes.append("bfp16ebs8")
        pre_cast_bf2bfp_nodes, pre_cast_bf2bfp_inits, pre_cast_bf2bfp_tvis = add_sd_cast_bf16_to_bfp(
            input_name, bfp_output_name, input_shape, domain
        )
        new_nodes.extend(pre_cast_bf2bfp_nodes)
        initializers.extend(pre_cast_bf2bfp_inits)
        tvis.extend(pre_cast_bf2bfp_tvis)

    # 2) BFP16 SDAdd
    sd_output_name = add_node.output[0] + f"_bfp.out{pass_id}"
    sd_output_tvi = onnx.helper.make_tensor_value_info(sd_output_name, onnx.TensorProto.UINT8, output_shape)
    tvis.append(sd_output_tvi)

    add_bfp_node = onnx.helper.make_node(
        "SDAdd_bfp",
        inputs=bfp_inputs,
        outputs=[sd_output_name],
        domain=domain,
        name=add_node.name,
    )
    copy_attributes(add_node, add_bfp_node)
    set_attribute(add_bfp_node, "in_dtypes", bfp_in_dtypes)
    set_attribute(add_bfp_node, "out_dtypes", ["bfp16ebs8"])
    new_nodes.append(add_bfp_node)

    # 3) Cast BFP16 -> BF16 using SDCastBfp2Bf
    post_cast_bfp2bf_nodes, post_cast_bfp2bf_inits, post_cast_bfp2bf_tvis = add_sd_cast_bfp_to_bf16(
        sd_output_name, add_node.output[0], output_shape, domain
    )
    new_nodes.extend(post_cast_bfp2bf_nodes)
    initializers.extend(post_cast_bfp2bf_inits)
    tvis.extend(post_cast_bfp2bf_tvis)

    return new_nodes, initializers, tvis


PATTERN = ["SDAdd([?,?,?], ?)"]
REPLACEMENT = replacement
