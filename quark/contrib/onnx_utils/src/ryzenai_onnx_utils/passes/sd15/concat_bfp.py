# Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.

import numpy as np
import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.matcher import (
    add_attribute,
    copy_attributes,
    get_shape,
    get_shapes,
    is_initializer,
    set_attribute,
)
from ryzenai_onnx_utils.typing import PassOutputArgs
from ryzenai_onnx_utils.utils import float_numpy_to_bfloat_tensor


def is_channel_supported(channel: int) -> bool:
    return channel >= 8


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    # Disable for dynamic shape models handled elsewhere
    concat_node = subgraph[0]

    domain = params.get_domain("SDConcat")

    input_shapes = get_shapes(concat_node.input, extractor)
    output_shape = get_shape(concat_node.output[0], extractor)
    if not is_channel_supported(output_shape[-1]):
        return subgraph, [], None
    if not is_channel_supported(input_shapes[0][-1]):
        return subgraph, [], None

    output_shape = get_shape(concat_node.output[0], extractor)

    tvis: list[onnx.ValueInfoProto] = []
    initializers: list[onnx.TensorProto] = []
    new_nodes: list[onnx.NodeProto] = []

    # 1) Cast BF16 -> BFP16 for each input using SDCastBf2Bfp (with per-input weights)
    bfp_inputs: list[str] = []
    for input_name in concat_node.input:
        if is_initializer(input_name, extractor):
            bfp_inputs.append(input_name)
            continue
        input_shape = get_shape(input_name, extractor)
        cast_bfp_wts = input_name + f"_bfp.wts{pass_id}"
        cast_wts_init = float_numpy_to_bfloat_tensor(np.zeros(64), cast_bfp_wts, True)
        initializers.append(cast_wts_init)
        cast_bfp_wts_tvi = onnx.helper.make_tensor_value_info(cast_bfp_wts, onnx.TensorProto.BFLOAT16, [64])
        tvis.append(cast_bfp_wts_tvi)
        bfp_output = input_name + f"_bfp.out{pass_id}"
        bfp_output_tvi = onnx.helper.make_tensor_value_info(bfp_output, onnx.TensorProto.UINT8, input_shape)
        tvis.append(bfp_output_tvi)
        bfp_inputs.append(bfp_output)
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

    # 2) BFP16 SDLayerNorm
    sd_output_name = concat_node.output[0] + f"_bfp.out{pass_id}"
    sd_output_tvi = onnx.helper.make_tensor_value_info(sd_output_name, onnx.TensorProto.UINT8, output_shape)
    tvis.append(sd_output_tvi)

    sd_concat_node = onnx.helper.make_node(
        "SDConcat_bfp",
        inputs=bfp_inputs,
        outputs=[sd_output_name],
        domain=domain,
        name=concat_node.name,
    )
    # Shape attributes (consistent with SDMulAdd)
    # DType attributes for BFP path
    copy_attributes(concat_node, sd_concat_node)
    set_attribute(sd_concat_node, "in_dtypes", ["bfp16ebs8", "bfp16ebs8"])
    set_attribute(sd_concat_node, "out_dtypes", ["bfp16ebs8"])
    new_nodes.append(sd_concat_node)

    # 3) Cast BFP16 -> BF16 using SDCastBfp2Bf, reuse first cast weight tensor
    cast_bfp_wts = sd_output_name + f"_bfp.wts{pass_id}"
    cast_wts_init = float_numpy_to_bfloat_tensor(np.zeros(64), cast_bfp_wts, True)
    post_cast_bfp2bf = onnx.helper.make_node(
        "SDCastBfp2Bf",
        inputs=[sd_output_name, cast_bfp_wts],
        outputs=concat_node.output,
        domain=domain,
        name=concat_node.name + f"_SDCastBfp2Bf_{pass_id}",
    )
    add_attribute(post_cast_bfp2bf, "input_shape", output_shape)
    add_attribute(post_cast_bfp2bf, "output_shape", output_shape)
    add_attribute(post_cast_bfp2bf, "in_dtypes", ["bfp16ebs8"])
    add_attribute(post_cast_bfp2bf, "out_dtypes", ["bfloat16"])
    new_nodes.append(post_cast_bfp2bf)
    initializers.append(cast_wts_init)
    return new_nodes, initializers, tvis


PATTERN = ["SDConcat([?,?], ?)"]
REPLACEMENT = replacement
