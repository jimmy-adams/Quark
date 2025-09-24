# Copyright (c) 2024 Advanced Micro Devices, Inc.

import logging
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import onnx
from ryzenai_dynamic_dispatch import sd

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.matcher import set_attribute
from ryzenai_onnx_utils.partitioner import get_dynamic_shape_candidate
from ryzenai_onnx_utils.typing import PassOutputArgs

_logger = logging.getLogger(__name__)


def get_activation_params(activation_shape: Sequence[int]) -> tuple[int, int]:
    if len(activation_shape) == 4:
        yi = activation_shape[1]
        xi = activation_shape[2]
    else:
        raise ValueError("the SDConv activation tensor should be 4 dimensions")
    return yi, xi


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    domain = params.get_domain("SDConv")
    conv = subgraph[0]
    op_type = conv.op_type

    activation_shape = onnx.helper.get_node_attr_value(conv, "input_shape")
    ofm_shape = onnx.helper.get_node_attr_value(conv, "output_shape")
    op_namespace = params.get_subgraph_op_namespace(subgraph)
    preemption = params.get_bool_attr("preemption", False)

    weight = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(conv.input[1], extractor)
    if len(conv.input) == 3:
        bias = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(conv.input[2], extractor)
    else:
        bias = np.zeros(
            ryzenai_onnx_utils.matcher.get_shape(conv.input[1], extractor)[0],
            dtype=np.float32,
        )

    weight_bfp: npt.NDArray[np.uint8]
    if any(isinstance(x, bytes) for x in activation_shape) and any(isinstance(x, bytes) for x in ofm_shape):
        candidates = get_dynamic_shape_candidate(
            [tuple(x.decode() for x in activation_shape), tuple(x.decode() for x in ofm_shape)],
            params.attributes,
        )
        activation_shape_0, ofm_shape_0 = candidates[0]
        yi0, xi0 = get_activation_params(activation_shape_0)
        yo0, xo0 = get_activation_params(ofm_shape_0)
        bfp_converter_shape_0 = np.array([yi0, xi0, yo0, xo0, activation_shape_0[0]], dtype=np.int32)
        try:
            activation_shape1_0 = np.array(onnx.helper.get_node_attr_value(conv, "input_shape1"), dtype=np.int32)
        except ValueError:
            activation_shape1_0 = np.array([yi0, xi0, yo0, xo0], dtype=np.int32)
        if op_namespace == "sd15" or op_namespace == "sd3":
            weight_bfp_golden: npt.NDArray[np.uint8] = sd.conv_to_bfp16_ctrlpkt_preempt(
                weight.astype(np.float32),
                bias.astype(np.float32),
                op_type,
                bfp_converter_shape_0,
                activation_shape1_0,
                True,  # enable ctrl_packet
                preemption,
            )

        for activation_shape_iter, ofm_shape_iter in candidates:
            _, yi, xi, _ = activation_shape_iter
            _, yo, xo, _ = ofm_shape_iter
            activation_shape1 = np.array([yi, xi, yo, xo], dtype=np.int32)
            bfp_converter_shape = np.array([yi, xi, yo, xo, activation_shape_iter[0]], dtype=np.int32)
            if op_namespace == "sd15" or op_namespace == "sd3":
                weight_bfp = sd.conv_to_bfp16_ctrlpkt_preempt(
                    weight.astype(np.float32),
                    bias.astype(np.float32),
                    op_type,
                    bfp_converter_shape,
                    activation_shape1,
                    True,  # enable ctrl_packet
                    preemption,
                )
            if activation_shape_iter == candidates[0][0] and ofm_shape_iter == candidates[0][1]:
                continue
            actual = (activation_shape_iter, weight_bfp.shape, ofm_shape_iter)
            expected = (candidates[0][0], weight_bfp_golden.shape, candidates[0][1])
            equal = weight_bfp.shape == weight_bfp_golden.shape and np.all(weight_bfp == weight_bfp_golden)
            _logger.debug(f"{actual} -> {weight_bfp.shape} is equal to {expected} -> {weight_bfp_golden.shape} {equal}")
            if not equal:
                _logger.warning(f"set weight_bfp of the last arg, {actual} -> {weight_bfp.shape}")
                # return subgraph, [], []

    elif all(isinstance(x, int) for x in activation_shape) and all(isinstance(x, int) for x in ofm_shape):
        yi, xi = get_activation_params(activation_shape)
        yo, xo = get_activation_params(ofm_shape)
        try:
            activation_shape1 = np.array(onnx.helper.get_node_attr_value(conv, "input_shape1"), dtype=np.int32)
        except ValueError:
            activation_shape1 = np.array([yi, xi, yo, xo], dtype=np.int32)
        if op_namespace == "sd15" or op_namespace == "sd3":  # fastpm
            bfp_converter_shape = np.array([yi, xi, yo, xo, activation_shape[0]], dtype=np.int32)
            weight_bfp = sd.conv_to_bfp16_ctrlpkt_preempt(
                weight.astype(np.float32),
                bias.astype(np.float32),
                op_type,
                bfp_converter_shape,
                activation_shape1,
                True,  # enable ctrl_packet
                preemption,
            )
        elif op_namespace == "phi3.5":  # non-fastpm
            bfp_converter_shape = np.array([yi, xi, yo, xo, activation_shape[0]], dtype=np.int32)
            weight_bfp = sd.conv_to_bfp16(
                weight.astype(np.float32),
                bias.astype(np.float32),
                op_type,
                bfp_converter_shape,
                activation_shape1,
            )

    weight_bfp_name = conv.input[1]
    weight_bfp_tensor = onnx.helper.make_tensor(
        weight_bfp_name,
        onnx.TensorProto.UINT8,
        weight_bfp.shape,
        weight_bfp.tobytes(),
        True,
    )
    new_initializers = [weight_bfp_tensor]

    if op_type == "SDConvAdd":
        inputs = [conv.input[0], weight_bfp_name, conv.input[-1]]
    else:
        inputs = [conv.input[0], weight_bfp_name]
    new_node = onnx.helper.make_node(
        op_type,
        inputs=inputs,
        outputs=conv.output,
        domain=domain,
        name=conv.name,
        bfp16_tensors=[weight_bfp_name],
        bfp16_shape_0=weight_bfp.shape,
    )
    ryzenai_onnx_utils.matcher.copy_attributes(conv, new_node)
    if op_type == "SDConv":
        set_attribute(new_node, "in_dtypes", ["bfloat16", "bfp16ebs8", "float", "bfloat16"])
    elif op_type == "SDConvAdd":
        set_attribute(
            new_node,
            "in_dtypes",
            ["bfloat16", "bfp16ebs8", "float", "bfloat16", "bfloat16"],
        )
    elif op_type == "SDConv_bfp":
        set_attribute(new_node, "in_dtypes", ["bfp16ebs8", "bfp16ebs8", "float", "bfp16ebs8"])
    return [new_node], new_initializers, []


PATTERN = [["SDConv([?,?,?], ?)"], ["SDConvAdd([?,?,?,?], ?)"], ["SDConv_bfp([?,?,?], ?)"]]
REPLACEMENT = [replacement] * len(PATTERN)
