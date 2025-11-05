# Copyright (C) 2024 - 2025 Advanced Micro Devices, Inc. All rights reserved.

import logging

import ml_dtypes
import numpy as np
import numpy.typing as npt
import onnx
from ryzenai_dynamic_dispatch import sd

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.matcher import (
    copy_attributes,
    get_attribute,
    get_initializer_as_numpy,
)
from ryzenai_onnx_utils.partitioner import get_dynamic_shape_candidate
from ryzenai_onnx_utils.typing import PassOutputArgs

_logger = logging.getLogger(__name__)


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    gemm = subgraph[0]
    domain = params.get_domain(gemm.op_type)

    activation_shape = onnx.helper.get_node_attr_value(gemm, "input_shape")
    if gemm.op_type == "SDSliceGemm" or gemm.op_type == "SDSliceGemm_bfp":
        slice_shape = onnx.helper.get_node_attr_value(gemm, "slice_shape")
        input_shape = onnx.helper.get_node_attr_value(gemm, "input_shape")
        activation_shape = slice_shape + input_shape
    weight = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(gemm.input[1], extractor)
    bias = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(gemm.input[2], extractor)
    op_type = gemm.op_type

    try:
        nonlinear = onnx.helper.get_node_attr_value(gemm, "nonlinear").decode()
    except ValueError:
        nonlinear = ""

    op_namespace = params.get_subgraph_op_namespace(subgraph)

    trans_head = get_attribute(gemm, "trans_head", 0)
    head_num = get_attribute(gemm, "head_num", 0)
    preemption = params.get_bool_attr("preemption", False)

    if trans_head:
        assert head_num > 0, f"Invalid head_num: {head_num}"

    weight_bfp: npt.NDArray[np.uint8]
    if any(isinstance(x, bytes) for x in activation_shape):
        activation_shape_candidates = get_dynamic_shape_candidate(
            [tuple(x if isinstance(x, int) else x.decode() for x in activation_shape)], params.attributes
        )
        if op_namespace == "sd15" or op_namespace == "sd3":  # fastpm
            weight_bfp_golden: npt.NDArray[np.uint8] = sd.gemm_to_bfp16_ctrlpkt_preempt(
                weight.astype(np.float32),
                bias.astype(np.float32),
                op_type,
                np.array(activation_shape_candidates[0][0], dtype=np.int32),
                True,
                trans_head,
                head_num,
                nonlinear,
                True,  # enable ctrl_packet
                preemption,  # enable preemption
            )
        for activation_shape in activation_shape_candidates:
            if op_namespace == "sd15" or op_namespace == "sd3":  # fastpm
                weight_bfp = sd.gemm_to_bfp16_ctrlpkt_preempt(
                    weight.astype(np.float32),
                    bias.astype(np.float32),
                    op_type,
                    np.array(activation_shape[0], dtype=np.int32),
                    True,
                    trans_head,
                    head_num,
                    nonlinear,
                    True,  # enable ctrl_packet
                    preemption,  # enable preemption
                )
            if activation_shape[0] == activation_shape_candidates[0][0]:
                continue
            is_equal = weight_bfp.shape == weight_bfp_golden.shape and np.all(weight_bfp == weight_bfp_golden)
            lhs = (activation_shape[0], weight_bfp.shape)
            rhs = (activation_shape_candidates[0][0], weight_bfp_golden.shape)
            _logger.debug(f"{lhs} -> {weight_bfp.shape} is equal to {rhs} -> {weight_bfp_golden.shape} {is_equal}")
            if not is_equal:
                _logger.warning(f"set weight_bfp of the last arg, {lhs} -> {weight_bfp.shape}")
    else:
        try:
            weight_bfp = sd.gemm_to_bfp16_ctrlpkt_preempt(
                weight.astype(np.float32),
                bias.astype(np.float32),
                op_type,
                np.array(activation_shape, dtype=np.int32),
                True,
                trans_head,
                head_num,
                nonlinear,
                True,  # enable ctrl_packet
                preemption,  # enable preemption
            )
        except RuntimeError as e:
            _logger.error("Weights shuffle failed: %s", e)
            return subgraph, [], []

    wts_bytes = weight_bfp.tobytes()
    if gemm.op_type == "SDGemmRN":
        scale_bf = get_initializer_as_numpy(gemm.input[-1], extractor).astype(ml_dtypes.bfloat16)
        wts_bytes = wts_bytes + scale_bf.tobytes()

    weight_bfp_name = gemm.input[1]
    weight_bfp_tensor = onnx.helper.make_tensor(
        weight_bfp_name,
        onnx.TensorProto.UINT8,
        [len(wts_bytes)],
        wts_bytes,
        True,
    )
    new_initializers = [weight_bfp_tensor]

    new_node = onnx.helper.make_node(
        op_type,
        inputs=[gemm.input[0], weight_bfp_name],
        outputs=gemm.output,
        domain=domain,
        name=gemm.name,
        bfp16_tensors=[weight_bfp_name],
        bfp16_shape_0=[len(wts_bytes)],
    )
    copy_attributes(gemm, new_node)

    return [new_node], new_initializers, []


PATTERN = [
    ["SDGemm([?,?,?], ?)"],
    ["SDGemm_bfp([?,?,?], ?)"],
    ["SDGemmRN([?,?,?,?], ?)"],
    ["SDSliceGemm([?,?,?], ?)"],
    ["SDSliceGemm_bfp([?,?,?], ?)"],
]
REPLACEMENT = [replacement] * len(PATTERN)
