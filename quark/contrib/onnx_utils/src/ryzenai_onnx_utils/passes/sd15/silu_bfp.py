# Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.

import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.matcher import (
    copy_attributes,
    get_shape,
    get_shapes,
    is_initializer,
    set_attribute,
)
from ryzenai_onnx_utils.transform.cast import add_sd_cast_bf16_to_bfp, add_sd_cast_bfp_to_bf16
from ryzenai_onnx_utils.typing import PassOutputArgs


def is_supported_shape(op_namespace: str, input_shapes: list[tuple[int | str, ...]]) -> bool:
    supported_shapes = {
        "sd15": {
            # (2, 64, 64, 320),
            # (2, 1280),
            (2, 32, 32, 320),
            (2, 32, 32, 640),
            (2, 16, 16, 640),
            (2, 16, 16, 1280),
            (2, 8, 8, 1280),
            (2, 8, 8, 2560),
            (2, 16, 16, 2560),
            (2, 16, 16, 1920),
            (2, 32, 32, 1920),
            (2, 32, 32, 1280),
            (2, 32, 32, 960),
            (2, 64, 64, 960),
            (2, 64, 64, 640),
        },
    }
    return (input_shapes[0]) in supported_shapes[op_namespace]


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    # Disable for dynamic shape models handled elsewhere
    silu_node = subgraph[0]
    domain = params.get_domain("SDSilu")
    op_namespace = params.get_subgraph_op_namespace(subgraph)
    input_shapes = get_shapes(silu_node.input, extractor)
    if not is_supported_shape(op_namespace, input_shapes):
        return subgraph, [], None

    output_shape = get_shape(silu_node.output[0], extractor)

    tvis: list[onnx.ValueInfoProto] = []
    initializers: list[onnx.TensorProto] = []
    new_nodes: list[onnx.NodeProto] = []

    # 1) Cast BF16 -> BFP16 for each input using SDCastBf2Bfp (with per-input weights)
    bfp_inputs: list[str] = []
    for input_name in silu_node.input:
        if is_initializer(input_name, extractor):
            bfp_inputs.append(input_name)
            continue
        input_shape = get_shape(input_name, extractor)
        bfp_output_name = input_name + f"_bfp.out{pass_id}"
        bfp_inputs.append(bfp_output_name)
        pre_cast_bf2bfp_nodes, pre_cast_bf2bfp_inits, pre_cast_bf2bfp_tvis = add_sd_cast_bf16_to_bfp(
            input_name, bfp_output_name, input_shape, domain
        )
        new_nodes.extend(pre_cast_bf2bfp_nodes)
        initializers.extend(pre_cast_bf2bfp_inits)
        tvis.extend(pre_cast_bf2bfp_tvis)

    # 2) BFP16 SDSilu
    sd_output_name = silu_node.output[0] + f"_bfp.out{pass_id}"
    sd_output_tvi = onnx.helper.make_tensor_value_info(sd_output_name, onnx.TensorProto.UINT8, output_shape)
    tvis.append(sd_output_tvi)

    silu_bfp_node = onnx.helper.make_node(
        "SDSilu_bfp",
        inputs=bfp_inputs,
        outputs=[sd_output_name],
        domain=domain,
        name=silu_node.name,
    )
    copy_attributes(silu_node, silu_bfp_node)
    set_attribute(silu_bfp_node, "in_dtypes", ["bfp16ebs8", "bfp16ebs8"])
    set_attribute(silu_bfp_node, "out_dtypes", ["bfp16ebs8"])
    new_nodes.append(silu_bfp_node)

    # 3) Cast BFP16 -> BF16 using SDCastBfp2Bf
    post_cast_bfp2bf_nodes, post_cast_bfp2bf_inits, post_cast_bfp2bf_tvis = add_sd_cast_bfp_to_bf16(
        sd_output_name, silu_node.output[0], input_shape, domain
    )
    new_nodes.extend(post_cast_bfp2bf_nodes)
    initializers.extend(post_cast_bfp2bf_inits)
    tvis.extend(post_cast_bfp2bf_tvis)

    return new_nodes, initializers, tvis


PATTERN = ["SDSilu([?,?,?], ?)"]
REPLACEMENT = replacement
