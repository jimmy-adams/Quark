# Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.

import numpy as np
import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.matcher import (
    add_attribute,
    copy_attributes,
    get_attribute,
    get_shape,
    get_shapes,
    is_initializer,
    set_attribute,
)
from ryzenai_onnx_utils.typing import PassOutputArgs
from ryzenai_onnx_utils.utils import float_numpy_to_bfloat_tensor


def is_channel_supported(channel: int) -> bool:
    return channel >= 8


def is_supported_shape(
    op_namespace: str, input_shapes: list[tuple[int | str, ...]], output_shape: tuple[int | str, ...]
) -> bool:
    supported_shapes = {
        "sd15": {
            # IC, IH, IW, OC, OH, OW, kh, kw
            (1280, 16, 16, 1280, 16, 16, 1, 1),
            (1280, 16, 16, 1280, 16, 16, 3, 3),
            (1280, 16, 16, 1280, 8, 8, 3, 3),
            (1280, 32, 32, 1280, 32, 32, 3, 3),
            (1280, 8, 8, 1280, 8, 8, 1, 1),
            (1280, 8, 8, 1280, 8, 8, 3, 3),
            (1920, 16, 16, 1280, 16, 16, 1, 1),
            (1920, 16, 16, 1280, 16, 16, 3, 3),
            (2560, 16, 16, 1280, 16, 16, 1, 1),
            (2560, 16, 16, 1280, 16, 16, 3, 3),
            (2560, 8, 8, 1280, 8, 8, 1, 1),
            (2560, 8, 8, 1280, 8, 8, 3, 3),
            (640, 16, 16, 1280, 16, 16, 1, 1),
            (640, 16, 16, 1280, 16, 16, 3, 3),
            (320, 64, 64, 320, 32, 32, 3, 3),
            (320, 64, 64, 320, 64, 64, 1, 1),
            (320, 64, 64, 320, 64, 64, 3, 3),
            # (4, 64, 64, 320, 64, 64, 3, 3),
            (640, 64, 64, 320, 64, 64, 1, 1),
            (640, 64, 64, 320, 64, 64, 3, 3),
            (960, 64, 64, 320, 64, 64, 1, 1),
            (960, 64, 64, 320, 64, 64, 3, 3),
            # (320, 64, 64, 4, 64, 64, 3, 3),
            (1280, 32, 32, 640, 32, 32, 1, 1),
            (1280, 32, 32, 640, 32, 32, 3, 3),
            (1920, 32, 32, 640, 32, 32, 1, 1),
            (1920, 32, 32, 640, 32, 32, 3, 3),
            (320, 32, 32, 640, 32, 32, 1, 1),
            (320, 32, 32, 640, 32, 32, 3, 3),
            (640, 32, 32, 640, 16, 16, 3, 3),
            (640, 32, 32, 640, 32, 32, 1, 1),
            (640, 32, 32, 640, 32, 32, 3, 3),
            (640, 64, 64, 640, 64, 64, 3, 3),
            (960, 32, 32, 640, 32, 32, 1, 1),
            (960, 32, 32, 640, 32, 32, 3, 3),
        }
    }
    ic = input_shapes[0][-1]
    ih = input_shapes[0][1]
    iw = input_shapes[0][2]
    oc = output_shape[-1]
    oh = output_shape[1]
    ow = output_shape[2]
    kh = input_shapes[1][1]
    kw = input_shapes[1][2]
    return (ic, ih, iw, oc, oh, ow, kh, kw) in supported_shapes[op_namespace]


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    # Disable for dynamic shape models handled elsewhere
    conv_node = subgraph[0]

    domain = params.get_domain("SDConv")

    input_shapes = get_shapes(conv_node.input, extractor)
    output_shape = get_shape(conv_node.output[0], extractor)
    original_output_shape = get_attribute(conv_node, "output_shape")

    if not is_supported_shape(params.get_subgraph_op_namespace(subgraph), input_shapes, original_output_shape):
        return subgraph, [], None

    output_shape = get_shape(conv_node.output[0], extractor)

    tvis: list[onnx.ValueInfoProto] = []
    initializers: list[onnx.TensorProto] = []
    new_nodes: list[onnx.NodeProto] = []

    # 1) Cast BF16 -> BFP16 for each input using SDCastBf2Bfp (with per-input weights)
    bfp_inputs: list[str] = []
    for input_name in conv_node.input:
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
    sd_output_name = conv_node.output[0] + f"_bfp.out{pass_id}"
    sd_output_tvi = onnx.helper.make_tensor_value_info(sd_output_name, onnx.TensorProto.UINT8, output_shape)
    tvis.append(sd_output_tvi)

    sd_conv_node = onnx.helper.make_node(
        "SDConv_bfp",
        inputs=bfp_inputs,
        outputs=[sd_output_name],
        domain=domain,
        name=conv_node.name,
    )
    # Shape attributes (consistent with SDMulAdd)
    # DType attributes for BFP path
    copy_attributes(conv_node, sd_conv_node)
    set_attribute(sd_conv_node, "in_dtypes", ["bfp16ebs8", "bfp16ebs8", "float"])
    set_attribute(sd_conv_node, "out_dtypes", ["bfp16ebs8"])
    new_nodes.append(sd_conv_node)

    # 3) Cast BFP16 -> BF16 using SDCastBfp2Bf, reuse first cast weight tensor
    cast_bfp_wts = sd_output_name + f"_bfp.wts{pass_id}"
    cast_wts_init = float_numpy_to_bfloat_tensor(np.zeros(64), cast_bfp_wts, True)
    post_cast_bfp2bf = onnx.helper.make_node(
        "SDCastBfp2Bf",
        inputs=[sd_output_name, cast_bfp_wts],
        outputs=conv_node.output,
        domain=domain,
        name=conv_node.name + f"_SDCastBfp2Bf_{pass_id}",
    )
    add_attribute(post_cast_bfp2bf, "input_shape", output_shape)
    add_attribute(post_cast_bfp2bf, "output_shape", output_shape)
    add_attribute(post_cast_bfp2bf, "in_dtypes", ["bfp16ebs8"])
    add_attribute(post_cast_bfp2bf, "out_dtypes", ["bfloat16"])
    new_nodes.append(post_cast_bfp2bf)
    initializers.append(cast_wts_init)
    return new_nodes, initializers, tvis


PATTERN = ["SDConv([?,?,?], ?)"]
REPLACEMENT = replacement
