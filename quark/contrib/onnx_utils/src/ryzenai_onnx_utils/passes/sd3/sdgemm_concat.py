# Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.

import logging

import ml_dtypes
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
    gemm_concat_node = subgraph[0]
    domain = params.get_domain(gemm_concat_node.op_type)

    num_heads = onnx.helper.get_node_attr_value(gemm_concat_node, "head_num")
    trans_head = get_attribute(gemm_concat_node, "trans_head", 0)
    (
        input_name_0,
        input_name_1,
        weights_name_0,
        bias_name_0,
        weights_name_1,
        bias_name_1,
    ) = gemm_concat_node.input[:6]

    weights_data_0 = get_initializer_as_numpy(weights_name_0, extractor)
    bias_data_0 = get_initializer_as_numpy(bias_name_0, extractor)
    weights_data_1 = get_initializer_as_numpy(weights_name_1, extractor)
    bias_data_1 = get_initializer_as_numpy(bias_name_1, extractor)

    gemm0_bmkn = get_shape(input_name_0, extractor) + get_shape(bias_name_0, extractor)
    gemm1_bmkn = get_shape(input_name_1, extractor) + get_shape(bias_name_1, extractor)
    preemption = params.get_bool_attr("preemption", False)

    if any(isinstance(x, str) for x in gemm0_bmkn) or any(isinstance(x, str) for x in gemm1_bmkn):
        gemm0_bmkn_candidates = get_dynamic_shape_candidate([gemm0_bmkn], params.attributes)
        gemm1_bmkn_candidates = get_dynamic_shape_candidate([gemm1_bmkn], params.attributes)
        assert (
            len(gemm0_bmkn_candidates) == len(gemm1_bmkn_candidates)
            or len(gemm0_bmkn_candidates) == 1
            or len(gemm1_bmkn_candidates) == 1
        )

        gemm0_bmkn_candidates_golden = gemm0_bmkn_candidates[0][0]
        gemm1_bmkn_candidates_golden = gemm1_bmkn_candidates[0][0]

        new_wts_golden = sd.gemm_concat_to_bfp16_preempt(
            gemm_concat_node.op_type,
            weights_data_0.astype(np.float32),
            bias_data_0.astype(np.float32),
            weights_data_1.astype(np.float32),
            bias_data_1.astype(np.float32),
            np.array(gemm0_bmkn_candidates_golden, dtype=np.int32),
            np.array(gemm1_bmkn_candidates_golden, dtype=np.int32),
            trans_head,
            num_heads,
            True,  # ctrl_packet
            preemption,
        )

        for idx in range(max(len(gemm0_bmkn_candidates), len(gemm1_bmkn_candidates))):
            gemm0_bmkn_candidates_current = (
                gemm0_bmkn_candidates[idx][0] if len(gemm0_bmkn_candidates) != 1 else gemm0_bmkn_candidates[0][0]
            )
            gemm1_bmkn_candidates_current = (
                gemm1_bmkn_candidates[idx][0] if len(gemm1_bmkn_candidates) != 1 else gemm1_bmkn_candidates[0][0]
            )

            new_wts = sd.gemm_concat_to_bfp16_preempt(
                gemm_concat_node.op_type,
                weights_data_0.astype(np.float32),
                bias_data_0.astype(np.float32),
                weights_data_1.astype(np.float32),
                bias_data_1.astype(np.float32),
                np.array(gemm0_bmkn_candidates_current, dtype=np.int32),
                np.array(gemm1_bmkn_candidates_current, dtype=np.int32),
                trans_head,
                num_heads,
                True,  # ctrl_packet
                preemption,
            )

            if (gemm0_bmkn_candidates_current == gemm0_bmkn_candidates_golden) and (
                gemm1_bmkn_candidates_current == gemm1_bmkn_candidates_golden
            ):
                continue
            is_equal = new_wts.shape == new_wts_golden.shape and np.all(new_wts == new_wts_golden)
            lhs = (
                gemm0_bmkn_candidates_current,
                gemm1_bmkn_candidates_current,
                new_wts.shape,
            )
            rhs = (
                gemm0_bmkn_candidates_golden,
                gemm1_bmkn_candidates_golden,
                new_wts_golden.shape,
            )
            _logger.debug(f"{lhs} -> {new_wts.shape} is equal to {rhs} -> {new_wts_golden.shape} {is_equal}")
            # ([2, 160, 1536, 1536], [2, 4096, 1536, 1536], (5419008,)) -> (5419008,) is equal to ([2, 160, 1536, 1536], [2, 1024, 1536, 1536], (5394432,)) -> (5394432,) False
            # WARNING:root:set weight_bfp of the last arg, ([2, 160, 1536, 1536], [2, 4096, 1536, 1536], (5419008,)) -> (5419008,)
            if not is_equal:
                _logger.warning(f"set weight_bfp of the last arg, {lhs} -> {new_wts.shape}")
    else:
        try:
            new_wts = sd.gemm_concat_to_bfp16_preempt(
                gemm_concat_node.op_type,
                weights_data_0.astype(np.float32),
                bias_data_0.astype(np.float32),
                weights_data_1.astype(np.float32),
                bias_data_1.astype(np.float32),
                np.array(gemm0_bmkn, dtype=np.int32),
                np.array(gemm1_bmkn, dtype=np.int32),
                trans_head,
                num_heads,
                True,  # ctrl_packet
                preemption,
            )
        except RuntimeError as e:
            _logger.error("Weights shuffle failed: %s", e)
            return subgraph, [], None

    wts_bytes = new_wts.tobytes()
    op_type = gemm_concat_node.op_type
    if op_type == "SDGemmRNConcat":
        scale_f_0 = get_initializer_as_numpy(gemm_concat_node.input[-2], extractor)
        scale_f_1 = get_initializer_as_numpy(gemm_concat_node.input[-1], extractor)
        scale_bf = np.concatenate([scale_f_0, scale_f_1]).astype(ml_dtypes.bfloat16)
        wts_bytes = wts_bytes + scale_bf.tobytes()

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
    new_inputs = [gemm_concat_node.input[0], gemm_concat_node.input[1], wts_name]

    sd_gemm_concat_node = onnx.helper.make_node(
        gemm_concat_node.op_type,
        inputs=new_inputs,
        outputs=gemm_concat_node.output,
        name=gemm_concat_node.name,
        domain=domain,
    )
    copy_attributes(gemm_concat_node, sd_gemm_concat_node)

    return [sd_gemm_concat_node], [wts_tensor], [wts_tvi]


PATTERN = [
    ["SDGemmConcat([?,?,?,?,?,?], ?)"],
    ["SDGemmRNConcat([?,?,?,?,?,?,?,?], ?)"],
    ["SDGemmConcat_bfp([?,?,?,?,?,?], ?)"],
]
REPLACEMENT = [replacement] * len(PATTERN)
