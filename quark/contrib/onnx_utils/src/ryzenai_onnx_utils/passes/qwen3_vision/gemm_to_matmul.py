# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.


import numpy as np
import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.transform.reshape import add_reshape
from ryzenai_onnx_utils.typing import PassOutputArgs


def is_supported_pattern(extractor, gemm):
    """Check if a Gemm node can be converted to MatMul+Add (2D output, init B and C)."""
    # MatMul only supports (M,K) * (K,N)
    if len(gemm.input) != 3:
        return False
    shapes = ryzenai_onnx_utils.matcher.get_shape(gemm.output[0], extractor)
    if len(shapes) != 2:
        return False
    transa = onnx.helper.get_node_attr_value(gemm, "transA")
    is_init_input_b = ryzenai_onnx_utils.matcher.is_initializer(gemm.input[1], extractor)
    is_init_input_c = ryzenai_onnx_utils.matcher.is_initializer(gemm.input[2], extractor)
    return not transa and is_init_input_b and is_init_input_c


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    _params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    """Replace Gemm (or Gemm+Gelu) with Reshape(2D->3D)+MatMul+Add, keeping 3D output."""
    gemm = subgraph[0]
    has_gelu = len(subgraph) == 2
    gelu = subgraph[1] if has_gelu else None

    if not is_supported_pattern(extractor, gemm):
        return subgraph, [], None

    alpha = onnx.helper.get_node_attr_value(gemm, "alpha")
    beta = onnx.helper.get_node_attr_value(gemm, "beta")
    transb = onnx.helper.get_node_attr_value(gemm, "transB")

    initializers: list[onnx.TensorProto] = []
    tvis = []
    new_nodes = []

    # Input A: ensure 3D for MatMul — reshape (M, K) -> (1, M, K), or use as-is if already 3D
    gemm_input_shape = list(ryzenai_onnx_utils.matcher.get_shape(gemm.input[0], extractor))
    if len(gemm_input_shape) == 2:
        matmul_input_shape = [1] + gemm_input_shape
        in_reshape_3d, in_reshape_tvis, in_reshape_tensor = add_reshape(
            gemm.input[0],
            gemm.input[0] + f"_{pass_id}_3dshape",
            gemm.input[0] + f"_{pass_id}_3d",
            ryzenai_onnx_utils.matcher.get_dtype(gemm.input[0], extractor),
            gemm_input_shape,
            matmul_input_shape,
            name=gemm.name + f"_{pass_id}_in_reshape_3d",
        )
        initializers.append(in_reshape_tensor)
        tvis.extend(in_reshape_tvis)
        new_nodes.append(in_reshape_3d)
        matmul_input_name = in_reshape_3d.output[0]
    else:
        matmul_input_shape = gemm_input_shape
        matmul_input_name = gemm.input[0]

    # Weight B: apply transB and alpha
    input_b = gemm.input[1]
    input_b_data = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(input_b, extractor)
    if transb:
        input_b_data = np.transpose(input_b_data)
    input_b_data = input_b_data * alpha
    input_b_shape = input_b_data.shape
    input_b_dtype = ryzenai_onnx_utils.matcher.get_dtype(input_b, extractor)
    input_b_name = input_b + f"_{pass_id}"
    input_b_tvi = onnx.helper.make_tensor_value_info(input_b_name, input_b_dtype, input_b_shape)
    input_b_tensor = onnx.helper.make_tensor(input_b_name, input_b_dtype, input_b_shape, input_b_data.tobytes(), True)
    initializers.append(input_b_tensor)
    tvis.append(input_b_tvi)

    matmul_out_shape = list(matmul_input_shape)
    matmul_out_shape[-1] = input_b_shape[1]
    matmul_out_dtype = ryzenai_onnx_utils.matcher.get_dtype(gemm.output[0], extractor)

    matmul_out_name = gemm.output[0] + "_matmul"

    matmul_output_tvi = onnx.helper.make_tensor_value_info(
        matmul_out_name,
        matmul_out_dtype,
        matmul_out_shape,
    )
    tvis.append(matmul_output_tvi)

    matmul_node = onnx.helper.make_node(
        "MatMul",
        inputs=[matmul_input_name, input_b_tensor.name],
        outputs=[matmul_out_name],
        name=gemm.name,
    )
    new_nodes.append(matmul_node)

    final_output_name = gelu.output[0] if has_gelu else gemm.output[0]

    # Add (optional bias) — output stays 3D
    if gemm.input[2] != "":
        add_output_name = final_output_name if not has_gelu else gemm.output[0] + f"_{pass_id}_add"

        # Bias: use original shape; Add broadcasts (1,M,N) + (M,N) or (1,M,N) + (N,)
        input_c_data = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(gemm.input[2], extractor)
        if beta != 1.0:
            input_c_data = input_c_data * beta
            c_shape = list(input_c_data.shape)
            c_dtype = ryzenai_onnx_utils.matcher.get_dtype(gemm.input[2], extractor)
            add_input_tvi = onnx.helper.make_tensor_value_info(
                gemm.input[2] + f"_{pass_id}_beta",
                c_dtype,
                c_shape,
            )
            tvis.append(add_input_tvi)
            add_input_tensor = onnx.helper.make_tensor(
                add_input_tvi.name,
                c_dtype,
                c_shape,
                input_c_data.tobytes(),
                True,
            )
            initializers.append(add_input_tensor)
            bias_add_input = add_input_tvi.name
        else:
            bias_add_input = gemm.input[2]

        add_node = onnx.helper.make_node(
            "Add",
            inputs=[matmul_out_name, bias_add_input],
            outputs=[add_output_name],
            name=gemm.name + f"_add_{pass_id}",
        )
        new_nodes.append(add_node)
        pre_gelu_name = add_output_name
    else:
        pre_gelu_name = matmul_out_name

    # Gelu (only when matching Gemm+Gelu)
    if has_gelu:
        gelu_node = onnx.helper.make_node(
            "Gelu",
            inputs=[pre_gelu_name],
            outputs=[final_output_name],
            name=gelu.name,
            domain=gelu.domain,
        )
        new_nodes.append(gelu_node)

    # Update value_info for the final output from 2D to 3D so that
    # downstream shapes propagate correctly through ORT.
    final_output_tvi = onnx.helper.make_tensor_value_info(
        final_output_name,
        matmul_out_dtype,
        matmul_out_shape,
    )
    tvis.append(final_output_tvi)

    return new_nodes, initializers, tvis


# Longer pattern first so Gemm+Gelu is matched before lone Gemm
PATTERN = [
    ["Gemm([?,?,?], b0)", "Gelu([b0], ?)"],
    ["Gemm([?,?,?], ?)"],
]
REPLACEMENT = [replacement] * len(PATTERN)
