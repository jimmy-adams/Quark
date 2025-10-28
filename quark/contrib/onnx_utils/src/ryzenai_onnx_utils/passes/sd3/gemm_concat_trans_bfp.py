# Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.

import numpy as np
import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.matcher import (
    add_attribute,
    copy_attributes,
    delete_attribute,
)
from ryzenai_onnx_utils.utils import float_numpy_to_bfloat_tensor


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
):
    gemm_concat = subgraph[0]
    domain = params.get_domain("SDGemmConcat_bfp")
    # preemption = params.get_bool_attr("preemption", False)
    (
        input_name_0,
        input_name_1,
        weights_name_0,
        bias_name_0,
        weights_name_1,
        bias_name_1,
    ) = gemm_concat.input[:6]

    tvis = []
    initializers = []
    gemm_input_shape_0 = ryzenai_onnx_utils.matcher.get_shape(gemm_concat.input[0], extractor)
    pre_cast_bfp_output_0 = gemm_concat.input[0] + f"_bfp.out{pass_id}"
    pre_cast_bfp_output_tvi_0 = onnx.helper.make_tensor_value_info(
        pre_cast_bfp_output_0, onnx.TensorProto.UINT8, gemm_input_shape_0
    )
    tvis.append(pre_cast_bfp_output_tvi_0)
    cast_bfp_wts_0 = gemm_concat.input[0] + f"_bfp.wts{pass_id}"
    wts_type = onnx.TensorProto.BFLOAT16
    cast_wts_init_0 = float_numpy_to_bfloat_tensor(np.zeros(64), cast_bfp_wts_0, True)
    initializers.append(cast_wts_init_0)
    wts_shape = [64]
    cast_bfp_wts_tvi_0 = onnx.helper.make_tensor_value_info(cast_bfp_wts_0, wts_type, wts_shape)
    tvis.append(cast_bfp_wts_tvi_0)

    pre_cast_bf2bfp_0 = onnx.helper.make_node(
        "SDCastBf2Bfp",
        inputs=[gemm_concat.input[0], cast_bfp_wts_0],
        outputs=[pre_cast_bfp_output_0],
        domain=domain,
        name=gemm_concat.input[0] + f"_SDCastBf2Bfp_{pass_id}",
    )
    add_attribute(pre_cast_bf2bfp_0, "input_shape", gemm_input_shape_0)
    add_attribute(pre_cast_bf2bfp_0, "output_shape", gemm_input_shape_0)
    add_attribute(pre_cast_bf2bfp_0, "in_dtypes", ["bfloat16"])
    add_attribute(pre_cast_bf2bfp_0, "out_dtypes", ["bfp16ebs8"])

    gemm_input_shape_1 = ryzenai_onnx_utils.matcher.get_shape(gemm_concat.input[1], extractor)
    pre_cast_bfp_output_1 = gemm_concat.input[1] + f"_bfp.out{pass_id}"
    pre_cast_bfp_output_tvi_1 = onnx.helper.make_tensor_value_info(
        pre_cast_bfp_output_1, onnx.TensorProto.UINT8, gemm_input_shape_1
    )
    tvis.append(pre_cast_bfp_output_tvi_1)
    cast_bfp_wts_1 = gemm_concat.input[1] + f"_bfp.wts{pass_id}"
    wts_type = onnx.TensorProto.BFLOAT16
    cast_wts_init_1 = float_numpy_to_bfloat_tensor(np.zeros(64), cast_bfp_wts_1, True)
    initializers.append(cast_wts_init_1)
    wts_shape = [64]
    cast_bfp_wts_tvi_1 = onnx.helper.make_tensor_value_info(cast_bfp_wts_1, wts_type, wts_shape)
    tvis.append(cast_bfp_wts_tvi_1)

    pre_cast_bf2bfp_1 = onnx.helper.make_node(
        "SDCastBf2Bfp",
        inputs=[gemm_concat.input[1], cast_bfp_wts_1],
        outputs=[pre_cast_bfp_output_1],
        domain=domain,
        name=gemm_concat.input[1] + f"_SDCastBf2Bfp_{pass_id}",
    )
    add_attribute(pre_cast_bf2bfp_1, "input_shape", gemm_input_shape_1)
    add_attribute(pre_cast_bf2bfp_1, "output_shape", gemm_input_shape_1)
    add_attribute(pre_cast_bf2bfp_1, "in_dtypes", ["bfloat16"])
    add_attribute(pre_cast_bf2bfp_1, "out_dtypes", ["bfp16ebs8"])

    gemm_output_shape = ryzenai_onnx_utils.matcher.get_shape(gemm_concat.output[0], extractor)
    gemm_output = gemm_concat.output[0] + f"_bfp.out{pass_id}"
    gemm_output_tvi = onnx.helper.make_tensor_value_info(gemm_output, onnx.TensorProto.UINT8, gemm_output_shape)
    tvis.append(gemm_output_tvi)

    new_input = [
        pre_cast_bfp_output_0,
        pre_cast_bfp_output_1,
        weights_name_0,
        bias_name_0,
        weights_name_1,
        bias_name_1,
    ]
    gemm_concat_trans_bfp = onnx.helper.make_node(
        "SDGemmConcat_bfp",
        inputs=new_input,
        outputs=[gemm_output],
        name=gemm_concat.name,
        domain=domain,
    )
    copy_attributes(gemm_concat, gemm_concat_trans_bfp)
    delete_attribute(gemm_concat_trans_bfp, "in_dtypes")
    delete_attribute(gemm_concat_trans_bfp, "out_dtypes")
    add_attribute(gemm_concat_trans_bfp, "in_dtypes", ["bfp16ebs8", "bfp16ebs8", "bfloat16"])
    add_attribute(gemm_concat_trans_bfp, "out_dtypes", ["bfp16ebs8"])

    post_cast_bfp2bf = onnx.helper.make_node(
        "SDCastBfp2Bf",
        inputs=[gemm_output, cast_bfp_wts_0],
        outputs=[gemm_concat.output[0]],
        domain=domain,
        name=f"{gemm_concat.output[0]}_SDCastBfp2Bf_{pass_id}",
    )
    add_attribute(post_cast_bfp2bf, "input_shape", gemm_output_shape)
    add_attribute(post_cast_bfp2bf, "output_shape", gemm_output_shape)
    add_attribute(post_cast_bfp2bf, "in_dtypes", ["bfp16ebs8"])
    add_attribute(post_cast_bfp2bf, "out_dtypes", ["bfloat16"])

    return (
        [pre_cast_bf2bfp_0, pre_cast_bf2bfp_1, gemm_concat_trans_bfp, post_cast_bfp2bf],
        initializers,
        tvis,
    )


PATTERN = ["SDGemmConcat([?, ?, ?, ?, ?, ?], ?)"]
REPLACEMENT = replacement
