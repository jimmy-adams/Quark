# Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.

import logging

import numpy as np
import onnx
from ryzenai_dynamic_dispatch import sd

import ryzenai_onnx_utils
from ryzenai_onnx_utils.matcher import (
    copy_attributes,
    get_attribute,
    get_initializer_as_numpy,
    get_shape,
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
    gemm_gemm_mul_add_node = subgraph[0]
    domain = params.get_domain(gemm_gemm_mul_add_node.op_type)

    (
        input_name_0,
        input_name_1,
        weights_name_0,
        bias_name_0,
        weights_name_1,
        bias_name_1,
    ) = gemm_gemm_mul_add_node.input[:6]

    weights_data_0 = get_initializer_as_numpy(weights_name_0, extractor)
    bias_data_0 = get_initializer_as_numpy(bias_name_0, extractor)
    weights_data_1 = get_initializer_as_numpy(weights_name_1, extractor)
    bias_data_1 = get_initializer_as_numpy(bias_name_1, extractor)

    gemm_bmkn = tuple(get_attribute(gemm_gemm_mul_add_node, "input_shape_0")) + get_shape(bias_name_0, extractor)
    input_shape_1 = get_shape(input_name_1, extractor)
    preemption = params.get_bool_attr("preemption", False)

    if any(isinstance(x, str) for x in gemm_bmkn) or any(isinstance(x, str) for x in input_shape_1):
        gemm_bmkn_candidates = get_dynamic_shape_candidate([gemm_bmkn], params.attributes)
        input_shape1_candidates = get_dynamic_shape_candidate([input_shape_1], params.attributes)
        assert (
            len(gemm_bmkn_candidates) == len(input_shape1_candidates)
            or len(gemm_bmkn_candidates) == 1
            or len(input_shape1_candidates) == 1
        )

        gemm_bmkn_candidates_golden = gemm_bmkn_candidates[0][0]
        input_shape1_candidates_golden = input_shape1_candidates[0][0]

        new_wts_golden = sd.gemm_gemm_mul_add_to_bfp16_preempt(
            gemm_gemm_mul_add_node.op_type,
            weights_data_0.astype(np.float32),
            bias_data_0.astype(np.float32),
            weights_data_1.astype(np.float32),
            bias_data_1.astype(np.float32),
            np.array(gemm_bmkn_candidates_golden, dtype=np.int32),
            np.array(input_shape1_candidates_golden, dtype=np.int32),
            True,  # ctrl_packet
            preemption,
        )

        for idx in range(len(gemm_bmkn_candidates)):
            gemm_bmkn_candidates_current = (
                gemm_bmkn_candidates[idx][0] if len(gemm_bmkn_candidates) != 1 else gemm_bmkn_candidates[0][0]
            )
            input_shape1_candidates_current = (
                input_shape1_candidates[idx][0] if len(input_shape1_candidates) != 1 else input_shape1_candidates[0][0]
            )

            new_wts = sd.gemm_gemm_mul_add_to_bfp16_preempt(
                gemm_gemm_mul_add_node.op_type,
                weights_data_0.astype(np.float32),
                bias_data_0.astype(np.float32),
                weights_data_1.astype(np.float32),
                bias_data_1.astype(np.float32),
                np.array(gemm_bmkn_candidates_current, dtype=np.int32),
                np.array(input_shape1_candidates_current, dtype=np.int32),
                True,  # ctrl_packet
                preemption,
            )

            if gemm_bmkn_candidates_current == gemm_bmkn_candidates_golden:
                continue
            is_equal = new_wts.shape == new_wts_golden.shape and np.all(new_wts == new_wts_golden)
            lhs = (
                gemm_bmkn_candidates_current,
                new_wts.shape,
            )
            rhs = (
                gemm_bmkn_candidates_golden,
                new_wts_golden.shape,
            )
            _logger.debug(f"{lhs} -> {new_wts.shape} is equal to {rhs} -> {new_wts_golden.shape} {is_equal}")
            if not is_equal:
                _logger.warning(f"set weight_bfp of the last arg, {lhs} -> {new_wts.shape}")
    else:
        try:
            new_wts = sd.gemm_gemm_mul_add_to_bfp16_preempt(
                gemm_gemm_mul_add_node.op_type,
                weights_data_0.astype(np.float32),
                bias_data_0.astype(np.float32),
                weights_data_1.astype(np.float32),
                bias_data_1.astype(np.float32),
                np.array(gemm_bmkn, dtype=np.int32),
                np.array(input_shape_1, dtype=np.int32),
                True,  # ctrl_packet
                preemption,
            )
        except RuntimeError as e:
            print(e)
            return subgraph, [], None

    wts_bytes = new_wts.tobytes()
    wts_name = weights_name_0 + "_" + weights_name_1
    dtype = onnx.TensorProto.UINT8
    wts_tensor = onnx.helper.make_tensor(
        name=wts_name,
        data_type=dtype,
        dims=[len(wts_bytes)],
        vals=wts_bytes,
        raw=True,
    )
    wts_tvi = onnx.helper.make_tensor_value_info(wts_name, dtype, [len(wts_bytes)])
    new_inputs = [gemm_gemm_mul_add_node.input[0], gemm_gemm_mul_add_node.input[1], wts_name]

    sd_gemm_gemm_mul_add_node = onnx.helper.make_node(
        gemm_gemm_mul_add_node.op_type,
        inputs=new_inputs,
        outputs=gemm_gemm_mul_add_node.output,
        name=gemm_gemm_mul_add_node.name,
        domain=domain,
    )
    copy_attributes(gemm_gemm_mul_add_node, sd_gemm_gemm_mul_add_node)

    return [sd_gemm_gemm_mul_add_node], [wts_tensor], [wts_tvi]


PATTERN = [
    ["SDGemmGemmMulAdd([?,?,?,?,?,?], ?)"],
    ["SDGemmGemmMulAdd_bfp([?,?,?,?,?,?], ?)"],
]
REPLACEMENT = [replacement] * len(PATTERN)
