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
from ryzenai_onnx_utils.typing import PassOutputArgs

_logger = logging.getLogger(__name__)


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    gemm_mul_add_node = subgraph[0]
    domain = params.get_domain(gemm_mul_add_node.op_type)

    (
        input_name_0,
        input_name_1,
        input_name_2,
        weights_name_0,
        bias_name_0,
    ) = gemm_mul_add_node.input[:5]

    preemption = params.get_bool_attr("preemption", False)
    dynamic_shape = params.get_bool_attr("dynamic_shape_graph", False)
    assert not preemption and not dynamic_shape, (
        "preemption and dynamic shape support for the GMA operator should be disabled in previous pass"
    )

    weights_data_0 = get_initializer_as_numpy(weights_name_0, extractor)
    bias_data_0 = get_initializer_as_numpy(bias_name_0, extractor)

    gemm_bmkn = tuple(get_attribute(gemm_mul_add_node, "input_shape_0")) + get_shape(bias_name_0, extractor)
    input_shape_1 = get_shape(input_name_1, extractor)

    try:
        new_wts = sd.gemm_mul_add_to_bfp16_preempt(
            gemm_mul_add_node.op_type,
            weights_data_0.astype(np.float32),
            bias_data_0.astype(np.float32),
            np.array(gemm_bmkn, dtype=np.int32),
            np.array(input_shape_1, dtype=np.int32),
            True,  # ctrl_packet
            preemption,
        )
    except RuntimeError as e:
        print(e)
        return subgraph, [], None

    wts_bytes = new_wts.tobytes()
    wts_name = weights_name_0 + "_gma"
    dtype = onnx.TensorProto.UINT8
    wts_tensor = onnx.helper.make_tensor(
        name=wts_name,
        data_type=dtype,
        dims=[len(wts_bytes)],
        vals=wts_bytes,
        raw=True,
    )
    wts_tvi = onnx.helper.make_tensor_value_info(wts_name, dtype, [len(wts_bytes)])
    new_inputs = [input_name_0, input_name_1, input_name_2, wts_name]

    sd_gemm_mul_add_node = onnx.helper.make_node(
        gemm_mul_add_node.op_type,
        inputs=new_inputs,
        outputs=gemm_mul_add_node.output,
        name=gemm_mul_add_node.name,
        domain=domain,
    )
    copy_attributes(gemm_mul_add_node, sd_gemm_mul_add_node)

    return [sd_gemm_mul_add_node], [wts_tensor], [wts_tvi]


PATTERN = [
    ["SDGemmMulAdd([?,?,?,?,?], ?)"],
]
REPLACEMENT = [replacement] * len(PATTERN)
