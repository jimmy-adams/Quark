# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

from contextlib import suppress

import ml_dtypes
import numpy as np
import onnx

import ryzenai_onnx_utils.matcher
import ryzenai_onnx_utils.transform.cast as cast
from ryzenai_onnx_utils.matcher import get_initializer_as_numpy, is_initializer
from ryzenai_onnx_utils.typing import PassOutputArgs, is_static_shape


def is_broadcastable(shape1: tuple, shape2: tuple) -> bool:
    for dim1, dim2 in zip(reversed(shape1), reversed(shape2), strict=False):
        if isinstance(dim1, str) or isinstance(dim2, str):
            continue
        if dim1 != dim2 and dim1 != 1 and dim2 != 1:
            return False
    return True


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    domain = params.get_domain("MLADFADD")
    add = subgraph[0]
    input_shape = ryzenai_onnx_utils.matcher.get_shape(add.input[0], extractor)
    input_shape_len = len(input_shape)
    input_shape2 = ryzenai_onnx_utils.matcher.get_shape(add.input[1], extractor)

    is_bias_add = is_initializer(add.input[1], extractor)
    if is_bias_add:
        if not is_broadcastable(input_shape, input_shape2):
            return subgraph, [], []
    else:
        if input_shape_len == 1 or len(input_shape2) == 1 or (input_shape_len != len(input_shape2)):
            return subgraph, [], []

    # for Qwen3-VL, there are small adds near the dynamic sin/cos calculation
    # with shape [1,1,64] in token fusion
    add_skip_threshold = params.get_int_attr("skip_small_n", 0)
    if (
        is_static_shape(input_shape)
        and add_skip_threshold >= input_shape[-1]
        and input_shape_len > 1
        and input_shape[-2] == 1
    ):
        return subgraph, [], None

    new_nodes = []
    new_tvis = []
    new_initializers: list[onnx.TensorProto] = []

    input_cast, input_cast_tvis = cast.add_cast_dtype_to_bfloat16_auto(add.input[0], pass_id, domain, extractor)
    new_nodes.extend(input_cast)
    new_tvis.extend(input_cast_tvis)

    if is_bias_add:
        output_shape = ryzenai_onnx_utils.matcher.get_shape(add.output[0], extractor)
        wts_data = get_initializer_as_numpy(add.input[1], extractor)
        if wts_data.shape != tuple(output_shape) and all(isinstance(dim, int) for dim in output_shape):
            with suppress(ValueError):
                wts_data = np.broadcast_to(wts_data, output_shape)

        wts_data_bf16 = wts_data.astype(ml_dtypes.bfloat16)
        wts_name = add.input[1] + "_bf16"
        new_tvis.append(onnx.helper.make_tensor_value_info(wts_name, onnx.TensorProto.BFLOAT16, wts_data_bf16.shape))
        new_initializers.append(
            onnx.helper.make_tensor(
                wts_name,
                onnx.TensorProto.BFLOAT16,
                wts_data_bf16.shape,
                wts_data_bf16.tobytes(),
                True,
            )
        )
        bf16_input_1 = wts_name
    else:
        input_cast_1, input_cast_1_tvis = cast.add_cast_dtype_to_bfloat16_auto(add.input[1], pass_id, domain, extractor)
        new_nodes.extend(input_cast_1)
        new_tvis.extend(input_cast_1_tvis)
        bf16_input_1 = input_cast_1[0].output[0]

    output_cast, output_cast_tvis = cast.add_cast_bfloat16_to_dtype_auto(add.output[0], pass_id, domain, extractor)
    new_nodes.extend(output_cast)
    new_tvis.extend(output_cast_tvis)

    elw_add = onnx.helper.make_node(
        "MLADFADD",
        inputs=[input_cast[0].output[0], bf16_input_1],
        outputs=[output_cast[0].input[0]],
        name=f"add_{pass_id}",
        domain=domain,
    )
    ryzenai_onnx_utils.matcher.add_attribute(elw_add, "add_with_bias", int(is_bias_add))
    ryzenai_onnx_utils.matcher.add_attribute(elw_add, "offload_npu", 1)
    lora = params.get_bool_attr("lora", False)
    if lora:
        ryzenai_onnx_utils.matcher.add_attribute(elw_add, "lora", lora)
    pdi_id = int(params.attributes.get("pdi_id", 0))
    if pdi_id != 0:
        ryzenai_onnx_utils.matcher.add_attribute(elw_add, "pdi_id", int(pdi_id))
    ryzenai_onnx_utils.matcher.add_attribute(elw_add, "op_version", params.attributes["mladf_version"])
    enable_ctrl_pkt = params.get_bool_attr("enable_ctrl_pkt", False)
    if enable_ctrl_pkt:
        ryzenai_onnx_utils.matcher.add_attribute(elw_add, "enable_ctrl_pkt", enable_ctrl_pkt)
    new_nodes.append(elw_add)

    return new_nodes, new_initializers, new_tvis


PATTERN = ["Add([?,?], ?)"]
REPLACEMENT = replacement
