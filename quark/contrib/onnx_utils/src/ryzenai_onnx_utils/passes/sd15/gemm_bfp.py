# Copyright (c) 2025 Advanced Micro Devices, Inc.

import numpy as np
import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.matcher import add_attribute, copy_attributes, set_attribute
from ryzenai_onnx_utils.typing import PassOutputArgs
from ryzenai_onnx_utils.utils import float_numpy_to_bfloat_tensor


def is_supported_shape(extractor, gemm, op_namespace) -> bool:
    gemm_input1_shape = ryzenai_onnx_utils.matcher.get_shape(gemm.input[0], extractor)
    gemm_input2_shape = ryzenai_onnx_utils.matcher.get_shape(gemm.input[1], extractor)
    supported_shapes = {
        "sd15": {
            ((2, 1024, 2560), (2560, 640)),
            ((2, 1024, 640), (640, 2560)),
            ((2, 1024, 640), (640, 640)),
            ((2, 256, 1280), (1280, 1280)),
            ((2, 256, 5120), (5120, 1280)),
            ((2, 4096, 1280), (1280, 320)),
            ((2, 4096, 320), (320, 1280)),
            ((2, 4096, 320), (320, 320)),
            ((2, 64, 1280), (1280, 1280)),
            ((2, 64, 1280), (1280, 5120)),
            ((2, 64, 5120), (5120, 1280)),
            ((2, 256, 1280), (1280, 5120)),
        },
    }
    return (gemm_input1_shape, gemm_input2_shape) in supported_shapes[op_namespace]


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    domain = params.get_domain("SDGemm_bfp")
    op_namespace = params.get_subgraph_op_namespace(subgraph)
    gemm = subgraph[0]
    # try:
    #     trans_head = onnx.helper.get_node_attr_value(gemm, "trans_head")
    #     print(f"trans_head: {trans_head}")
    #     if trans_head:
    #         return subgraph, [], None
    # except:
    #     pass
    if not is_supported_shape(extractor, gemm, op_namespace):
        return subgraph, [], None

    new_nodes = []
    tvis = []
    initializers: list[onnx.TensorProto] = []

    input_shape = ryzenai_onnx_utils.matcher.get_shape(gemm.input[0], extractor)
    cast_bfp_wts = gemm.input[0] + f"_bfp.wts{pass_id}"
    cast_wts_init = float_numpy_to_bfloat_tensor(np.zeros(64), cast_bfp_wts, True)
    initializers.append(cast_wts_init)
    cast_bfp_wts_tvi = onnx.helper.make_tensor_value_info(cast_bfp_wts, onnx.TensorProto.BFLOAT16, [64])
    tvis.append(cast_bfp_wts_tvi)
    input_bfp = gemm.input[0] + f"_bfp.out{pass_id}"
    input_bfp_tvi = onnx.helper.make_tensor_value_info(input_bfp, onnx.TensorProto.UINT8, input_shape)
    tvis.append(input_bfp_tvi)
    pre_cast_bf2bfp = onnx.helper.make_node(
        "SDCastBf2Bfp",
        inputs=[gemm.input[0], cast_bfp_wts],
        outputs=[input_bfp],
        domain="com.ryzenai",
        name=gemm.input[0] + f"_SDCastBf2Bfp_{pass_id}",
    )
    add_attribute(pre_cast_bf2bfp, "input_shape", input_shape)
    add_attribute(pre_cast_bf2bfp, "output_shape", input_shape)
    add_attribute(pre_cast_bf2bfp, "in_dtypes", ["bfloat16"])
    add_attribute(pre_cast_bf2bfp, "out_dtypes", ["bfp16ebs8"])
    new_nodes.append(pre_cast_bf2bfp)
    # 2) BFP16 SDGemm
    output_shape = ryzenai_onnx_utils.matcher.get_shape(gemm.output[0], extractor)
    gemm_bfp_output_name = gemm.output[0] + f"_bfp.out{pass_id}"
    gemm_bfp_output_tvi = onnx.helper.make_tensor_value_info(gemm_bfp_output_name, onnx.TensorProto.UINT8, output_shape)
    tvis.append(gemm_bfp_output_tvi)

    sd_gemm_node = onnx.helper.make_node(
        "SDGemm_bfp",
        inputs=[input_bfp, gemm.input[1], gemm.input[2]],
        outputs=[gemm_bfp_output_name],
        domain=domain,
        name=gemm.name,
    )
    # Shape attributes (consistent with SDGemm)
    # DType attributes for BFP path
    copy_attributes(gemm, sd_gemm_node)
    set_attribute(sd_gemm_node, "in_dtypes", ["bfp16ebs8", "bfp16ebs8", "bfloat16"])
    set_attribute(sd_gemm_node, "out_dtypes", ["bfp16ebs8"])
    new_nodes.append(sd_gemm_node)

    # 3) Cast BFP16 -> BF16 using SDCastBfp2Bf, reuse first cast weight tensor
    cast_bfp_wts = gemm_bfp_output_name + f".wts{pass_id}"
    cast_wts_init = float_numpy_to_bfloat_tensor(np.zeros(64), cast_bfp_wts, True)
    post_cast_bfp2bf = onnx.helper.make_node(
        "SDCastBfp2Bf",
        inputs=[gemm_bfp_output_name, cast_bfp_wts],
        outputs=gemm.output,
        domain="com.ryzenai",
        name=gemm.name + f"_SDCastBfp2Bf_{pass_id}",
    )
    add_attribute(post_cast_bfp2bf, "input_shape", output_shape)
    add_attribute(post_cast_bfp2bf, "output_shape", output_shape)
    add_attribute(post_cast_bfp2bf, "in_dtypes", ["bfp16ebs8"])
    add_attribute(post_cast_bfp2bf, "out_dtypes", ["bfloat16"])
    new_nodes.append(post_cast_bfp2bf)
    initializers.append(cast_wts_init)

    return new_nodes, initializers, tvis


PATTERN = ["SDGemm([?,?,?], ?)"]
REPLACEMENT = replacement
