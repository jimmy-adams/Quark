# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

import logging

import numpy as np
import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.transform.cast import float16_to_float, float_to_float16
from ryzenai_onnx_utils.typing import PassOutputArgs

_logger = logging.getLogger(__name__)


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    (matmul,) = subgraph

    if matmul.domain != "com.microsoft":
        return subgraph, [], None

    input_dtype = ryzenai_onnx_utils.matcher.get_dtype(matmul.input[0], extractor)
    if input_dtype != onnx.TensorProto.FLOAT16:
        return subgraph, [], None

    domain = params.get_domain("CastAvx")

    tvis = []
    new_nodes = []
    new_initializers = []

    def cast_fp16_inputs(input_name: str, index: int) -> str:
        """Convert an FP16 input to FP32.

        Initializers are converted directly (new TensorProto returned in
        new_initializers). Dynamic inputs get a Cast node inserted instead.
        Returns the (possibly new) input name to use in the rebuilt node.
        """
        dtype = ryzenai_onnx_utils.matcher.get_dtype(input_name, extractor)
        if dtype != onnx.TensorProto.FLOAT16:
            return input_name

        if ryzenai_onnx_utils.matcher.is_initializer(input_name, extractor):
            array = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(input_name, extractor)
            new_name = input_name + ".fp32"
            new_initializers.append(onnx.numpy_helper.from_array(array.astype(np.float32), name=new_name))
            return new_name

        cast_output = input_name + f".out{pass_id}"
        shape = ryzenai_onnx_utils.matcher.get_shape(input_name, extractor)
        cast_node, cast_tvi = float16_to_float(input_name, cast_output, shape, domain)
        cast_node.name += f".{index}"
        tvis.extend(cast_tvi)
        new_nodes.append(cast_node)
        return cast_output

    # Build input list, casting activations (0), scales (2), and bias (5) if FP16.
    # Weights (1) and zero-points (3) are quantized integers — leave them unchanged.
    new_inputs = list(matmul.input)
    for i in [0, 2, 5]:
        if i < len(new_inputs) and new_inputs[i]:
            new_inputs[i] = cast_fp16_inputs(new_inputs[i], i)

    # Reconstruct the MatMulNBits node with FP32 inputs and an intermediate output
    matmul_output = matmul.output[0] + f".out{pass_id}"
    matmul_node = onnx.helper.make_node(
        "MatMulNBits",
        inputs=new_inputs,
        outputs=[matmul_output],
        domain="com.microsoft",
        name=matmul.name,
    )
    attributes_to_copy = ["accuracy_level", "bits", "block_size", "K", "N"]
    for key in attributes_to_copy:
        if ryzenai_onnx_utils.matcher.has_attribute(matmul, key):
            value = ryzenai_onnx_utils.matcher.get_attribute(matmul, key)
            ryzenai_onnx_utils.matcher.add_attribute(matmul_node, key, value)
    new_nodes.append(matmul_node)

    # Cast FP32 output back to FP16
    output_shape = ryzenai_onnx_utils.matcher.get_shape(matmul.output[0], extractor)
    post_cast, post_cast_tvi = float_to_float16(matmul_output, matmul.output[0], output_shape, domain)
    tvis.extend(post_cast_tvi)
    new_nodes.append(post_cast)

    return new_nodes, new_initializers, tvis


PATTERN = ["MatMulNBits([?,?,?,?], ?)"]
REPLACEMENT = replacement
