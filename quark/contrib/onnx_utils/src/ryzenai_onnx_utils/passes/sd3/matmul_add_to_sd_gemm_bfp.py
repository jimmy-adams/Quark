# Copyright (C) 2024 - 2025 Advanced Micro Devices, Inc. All rights reserved.


import numpy as np
import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.matcher import add_attribute
from ryzenai_onnx_utils.passes.sd15.matmul_add_to_sd_gemm import get_matmul_params
from ryzenai_onnx_utils.transform.cast import (
    add_cast_bfloat16_to_dtype,
    add_cast_dtype_to_bfloat16,
)
from ryzenai_onnx_utils.typing import PassOutputArgs
from ryzenai_onnx_utils.utils import float_numpy_to_bfloat_tensor


def is_supported_pattern(extractor, matmul, add, op_namespace) -> bool:
    if len(matmul.input) != 2:
        return False
    matmul_input1_shape = ryzenai_onnx_utils.matcher.get_shape(matmul.input[0], extractor)
    matmul_input2_shape = ryzenai_onnx_utils.matcher.get_shape(matmul.input[1], extractor)
    if not ryzenai_onnx_utils.matcher.is_initializer(matmul.input[1], extractor):
        return False
    if len(ryzenai_onnx_utils.matcher.get_shape(matmul.input[1], extractor)) != 2:
        return False
    if add:
        if ryzenai_onnx_utils.matcher.has_multiple_successors(matmul.output[0], extractor.graph):
            return False
        if len(add.input) != 2:
            return False
        add_init = ryzenai_onnx_utils.matcher.find_initializers_by_nodes(extractor, add, False)
        if len(add_init) is None:
            return False
        add_shape = ryzenai_onnx_utils.matcher.get_shape(add_init[0], extractor)
        if len(add_shape) != 1:
            return False

    supported_shape = {
        "sd3": {
            # 512 mmdit
            # ((2, 1024, 1536), (1536, 1536)),
            ((2, 1024, 6144), (6144, 1536)),
            ((2, 1024, 1536), (1536, 64)),
            # ((2, 160, 1536), (1536, 1536)),
            ((2, 160, 4096), (4096, 1536)),
            ((2, 160, 6144), (6144, 1536)),
            ((2, 1024, 1536), (1536, 6144)),
            ((2, 160, 1536), (1536, 6144)),
            # 1024 mmdit
            # ((2, 4096, 1536), (1536, 1536)),
            ((2, 4096, 1536), (1536, 6144)),  # gemm + gelu
            ((2, 4096, 6144), (6144, 1536)),
            ((2, 4096, 1536), (1536, 64)),
        },
    }
    return (matmul_input1_shape, matmul_input2_shape) in supported_shape[op_namespace]


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    domain = params.get_domain("SDGemm_bfp")
    op_namespace = params.get_subgraph_op_namespace(subgraph)
    if len(subgraph) >= 2 and subgraph[1].op_type == "Add":
        (matmul, add) = subgraph[:2]
    else:
        matmul = subgraph[0]
        add = None

    if not is_supported_pattern(extractor, matmul, add, op_namespace):
        return subgraph, [], None
    tvis = []
    initializers: list[onnx.TensorProto] = []
    pre_cast_output = matmul.input[0] + f".out{pass_id}"
    matmul_input_shape = ryzenai_onnx_utils.matcher.get_shape(matmul.input[0], extractor)
    pre_cast, pre_cast_tvi = add_cast_dtype_to_bfloat16(
        matmul.input[0],
        pre_cast_output,
        matmul_input_shape,
        domain,
        ryzenai_onnx_utils.matcher.get_dtype(matmul.input[0], extractor),
    )
    tvis.extend(pre_cast_tvi)
    # bf16 to bfp16
    pre_cast_bfp_output = matmul.input[0] + f"_bfp.out{pass_id}"
    pre_cast_bfp_output_tvi = onnx.helper.make_tensor_value_info(
        pre_cast_bfp_output, onnx.TensorProto.UINT8, matmul_input_shape
    )
    tvis.append(pre_cast_bfp_output_tvi)
    cast_bfp_wts = matmul.input[0] + f"_bfp.wts{pass_id}"
    wts_type = onnx.TensorProto.BFLOAT16
    cast_wts_init = float_numpy_to_bfloat_tensor(np.zeros(64), cast_bfp_wts, True)
    initializers.append(cast_wts_init)
    wts_shape = [64]
    cast_bfp_wts_tvi = onnx.helper.make_tensor_value_info(cast_bfp_wts, wts_type, wts_shape)
    tvis.append(cast_bfp_wts_tvi)

    pre_cast_bf2bfp = onnx.helper.make_node(
        "SDCastBf2Bfp",
        inputs=[pre_cast_output, cast_bfp_wts],
        outputs=[pre_cast_bfp_output],
        domain="com.ryzenai",
        name=matmul.input[0] + f"_SDCastBf2Bfp_{pass_id}",
    )
    add_attribute(pre_cast_bf2bfp, "input_shape", matmul_input_shape)
    add_attribute(pre_cast_bf2bfp, "output_shape", matmul_input_shape)
    add_attribute(pre_cast_bf2bfp, "in_dtypes", ["bfloat16"])
    add_attribute(pre_cast_bf2bfp, "out_dtypes", ["bfp16ebs8"])

    matmul_weight = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(matmul.input[1], extractor)
    assert len(matmul_weight.shape) == 2

    if add:
        (add_init,) = ryzenai_onnx_utils.matcher.find_initializers_by_nodes(extractor, add, False)
        bias_shape = ryzenai_onnx_utils.matcher.get_shape(add_init)
        bias_name = add_init.name
        n = (ryzenai_onnx_utils.matcher.get_shape(add.output[0], extractor))[-1]
        assert bias_shape == (n,)
    else:
        bias_name = matmul.output[0] + "_fake_bias"
        bias_shape = ryzenai_onnx_utils.matcher.get_shape(matmul.output[0], extractor)[-1:]
        dtype = ryzenai_onnx_utils.matcher.get_dtype(matmul.output[0], extractor)
        bias_tvi = onnx.helper.make_tensor_value_info(
            bias_name,
            dtype,
            bias_shape,
        )
        bias_tensor = onnx.helper.make_tensor(
            bias_name,
            dtype,
            bias_shape,
            np.zeros(bias_shape, dtype=matmul_weight.dtype),
        )
        initializers.append(bias_tensor)
        tvis.append(bias_tvi)
    matmul_output_shape = ryzenai_onnx_utils.matcher.get_shape(matmul.output[0], extractor)
    gemm_output = subgraph[-1].output[0] + f".out{pass_id}"
    gemm_output_tvi = onnx.helper.make_tensor_value_info(gemm_output, onnx.TensorProto.UINT8, matmul_output_shape)
    gemm_output_bf16 = subgraph[-1].output[0] + f".out_bf16{pass_id}"
    gemm_output_bf16_tvi = onnx.helper.make_tensor_value_info(
        gemm_output_bf16, onnx.TensorProto.BFLOAT16, matmul_output_shape
    )
    tvis.append(gemm_output_tvi)
    tvis.append(gemm_output_bf16_tvi)
    gemm_node = onnx.helper.make_node(
        "SDGemm_bfp",
        inputs=[pre_cast_bfp_output, matmul.input[1], bias_name],
        outputs=[gemm_output],
        name=matmul.name,
        domain=domain,
    )
    matmul_input_shape = ryzenai_onnx_utils.matcher.get_shape(matmul.input[0], extractor)
    matmul_weight_shape = ryzenai_onnx_utils.matcher.get_shape(matmul.input[1], extractor)
    matmul_output_shape = ryzenai_onnx_utils.matcher.get_shape(matmul.output[0], extractor)
    B, M, K, N = get_matmul_params(matmul_input_shape, matmul_weight_shape, matmul_output_shape)
    add_attribute(gemm_node, "input_shape", [B, M, K])
    add_attribute(gemm_node, "in_dtypes", ["bfp16ebs8", "bfp16ebs8", "bfloat16"])
    add_attribute(gemm_node, "out_dtypes", ["bfp16ebs8"])
    add_attribute(gemm_node, "output_shape", [B, M, N])
    add_attribute(gemm_node, "weight_shape", [K, N])
    add_attribute(gemm_node, "bias_enable", True)
    if "Gelu" in [op.op_type for op in subgraph]:
        add_attribute(gemm_node, "nonlinear", "Gelu")
    post_cast_bfp2bf = onnx.helper.make_node(
        "SDCastBfp2Bf",
        inputs=[gemm_output, cast_bfp_wts],
        outputs=[gemm_output_bf16],
        domain="com.ryzenai",
        name=f"{matmul.output[0]}_SDCastBfp2Bf_{pass_id}",
    )
    add_attribute(post_cast_bfp2bf, "input_shape", matmul_output_shape)
    add_attribute(post_cast_bfp2bf, "output_shape", matmul_output_shape)
    add_attribute(post_cast_bfp2bf, "in_dtypes", ["bfp16ebs8"])
    add_attribute(post_cast_bfp2bf, "out_dtypes", ["bfloat16"])
    post_cast, post_cast_tvi = add_cast_bfloat16_to_dtype(
        gemm_output_bf16,
        subgraph[-1].output[0],
        ryzenai_onnx_utils.matcher.get_shape(subgraph[-1].output[0], extractor),
        domain,
        ryzenai_onnx_utils.matcher.get_dtype(subgraph[-1].output[0], extractor),
    )
    tvis.extend(post_cast_tvi)
    return (
        [*pre_cast, pre_cast_bf2bfp, gemm_node, post_cast_bfp2bf, *post_cast],
        initializers,
        tvis,
    )


PATTERN = [
    ["MatMul([?,?], b0)", "Add([?,b0], b1)", "Reshape([b1, ?], ?)"],
    ["MatMul([?,?], b0)", "Add([b0, ?], b1)", "Reshape([b1, ?], ?)"],
    ["MatMul([?,?], b0)", "Add([?, b0], b1)", "Gelu([b1], ?)"],
    ["MatMul([?,?], b0)", "Add([?,b0], ?)"],
    ["MatMul([?,?], b0)", "Add([b0,?], ?)"],
    ["MatMul([?,?], b0)", "Reshape([b0, ?], ?)"],
    ["MatMul([?,?], b0)"],
]
REPLACEMENT = [replacement] * len(PATTERN)
