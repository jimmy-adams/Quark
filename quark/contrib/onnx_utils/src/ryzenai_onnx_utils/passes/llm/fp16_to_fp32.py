# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass converts operators in FP16 in the original domains explicitly to FP32.

ORT has no support for some FP16 operators on CPU so those operators will be
implictly cast to FP32 anyway so let's make it explicit to reduce casting in
the model.
"""

import logging

import numpy as np
import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.transform.cast import float16_to_float, float_to_float16
from ryzenai_onnx_utils.typing import PassOutputArgs, SubPass

_logger = logging.getLogger(__name__)

OPERATORS_TO_REPLACE = {
    "Div": {"inputs_to_cast": [0, 1], "outputs_to_cast": [0], "domain": {"ai.onnx", ""}},
    "MatMulNBits": {"inputs_to_cast": [0, 2, 5], "outputs_to_cast": [0], "domain": {"com.microsoft"}},
    "Mul": {"inputs_to_cast": [0, 1], "outputs_to_cast": [0], "domain": {"ai.onnx", ""}},
    "SimplifiedLayerNormalization": {"inputs_to_cast": [0, 1], "outputs_to_cast": [0], "domain": {"ai.onnx", ""}},
    "Tanh": {"inputs_to_cast": [0], "outputs_to_cast": [0], "domain": {"ai.onnx", ""}},
}


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    node = subgraph[0]
    if node.op_type not in OPERATORS_TO_REPLACE:
        _logger.warning(f"Node op_type {node.op_type} not in expected operators list.")
        return subgraph, [], None

    node_config = OPERATORS_TO_REPLACE[node.op_type]

    if node.domain not in node_config["domain"]:
        return subgraph, [], None

    # Check if ANY input that we'd cast is FP16 (not just the first one).
    any_input_fp16 = any(
        i < len(node.input)
        and node.input[i]
        and ryzenai_onnx_utils.matcher.get_dtype(node.input[i], extractor) == onnx.TensorProto.FLOAT16
        for i in node_config["inputs_to_cast"]
    )
    if not any_input_fp16:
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

    new_inputs = list(node.input)
    for i in node_config["inputs_to_cast"]:
        if i < len(new_inputs) and new_inputs[i]:
            new_inputs[i] = cast_fp16_inputs(new_inputs[i], i)

    # Add an output cast back to FP16
    new_outputs = list(node.output)
    for i in node_config["outputs_to_cast"]:
        if i < len(new_outputs) and new_outputs[i]:
            output_dtype = ryzenai_onnx_utils.matcher.get_dtype(node.output[i], extractor)
            if output_dtype != onnx.TensorProto.FLOAT16:
                continue
            new_outputs[i] = new_outputs[i] + f".out{pass_id}"
            # Cast FP32 output back to FP16
            output_shape = ryzenai_onnx_utils.matcher.get_shape(node.output[i], extractor)
            post_cast, post_cast_tvi = float_to_float16(new_outputs[i], node.output[i], output_shape, domain)
            tvis.extend(post_cast_tvi)
            new_nodes.append(post_cast)

    new_node = onnx.helper.make_node(
        node.op_type,
        inputs=new_inputs,
        outputs=new_outputs,
        domain=node.domain,
        name=node.name,
    )
    ryzenai_onnx_utils.matcher.copy_attributes(node, new_node)
    new_nodes.append(new_node)

    return new_nodes, new_initializers, tvis


PATTERN = [
    SubPass("Div", ["Div([?,?], ?)"]),
    SubPass("MatMulNBits", ["MatMulNBits([?,?,?,?,?,?], ?)"]),
    SubPass("Mul", ["Mul([?,?], ?)"]),
    SubPass("SLRN", ["SimplifiedLayerNormalization([?,?,?], ?)"]),
    SubPass("Tanh", ["Tanh([?,?], ?)"]),
]
REPLACEMENT = replacement
