# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

from contextlib import suppress

import numpy as np
import onnx

import ryzenai_onnx_utils.matcher
import ryzenai_onnx_utils.transform.cast as cast
from ryzenai_onnx_utils.matcher import get_initializer_or_const, is_initializer_or_const
from ryzenai_onnx_utils.typing import PassOutputArgs, is_static_shape
from ryzenai_onnx_utils.utils import float_numpy_to_bfloat_tensor, is_broadcastable

from ..hybrid_llm_prune_logits import prune_config


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    domain = params.get_domain("ELWMUL")
    mul = subgraph[0]
    if not params.get_bool_attr("dd_fuse_mul", True):
        return subgraph, [], []
    input_shape = ryzenai_onnx_utils.matcher.get_shape(mul.input[0], extractor)
    input_shape_len = len(input_shape)
    input_shape2 = ryzenai_onnx_utils.matcher.get_shape(mul.input[1], extractor)

    if len(input_shape) == 1:
        return subgraph, [], []
    # for Qwen3-VL, there are small muls near the dynamic sin/cos calculation
    # with shape [1,1,64] in token fusion
    mul_skip_threshold = params.get_int_attr("skip_small_n", 0)
    if (
        is_static_shape(input_shape)
        and mul_skip_threshold >= input_shape[-1]
        and input_shape_len > 1
        and input_shape[-2] == 1
    ):
        return subgraph, [], None
    is_second_const = bool(is_initializer_or_const(mul.input[1], extractor))
    if is_second_const:
        if not is_broadcastable(input_shape, input_shape2):
            return subgraph, [], []
    else:
        if len(input_shape2) == 1 or len(input_shape) != len(input_shape2):
            return subgraph, [], []

    new_nodes = []
    new_tvis = []
    new_initializers: list[onnx.TensorProto] = []

    input_cast, input_cast_tvis = cast.add_cast_dtype_to_bfloat16_auto(mul.input[0], pass_id, domain, extractor)
    new_nodes.extend(input_cast)
    new_tvis.extend(input_cast_tvis)

    if is_second_const:
        output_shape = ryzenai_onnx_utils.matcher.get_shape(mul.output[0], extractor)
        wts_data = get_initializer_or_const(mul.input[1], extractor)
        if wts_data.shape != tuple(output_shape) and all(isinstance(dim, int) for dim in output_shape):
            with suppress(ValueError):
                wts_data = np.broadcast_to(wts_data, output_shape)

        wts_name = mul.input[1] + "_bf16"
        bf16_tensor = float_numpy_to_bfloat_tensor(wts_data, wts_name)
        new_tvis.append(onnx.helper.make_tensor_value_info(wts_name, onnx.TensorProto.BFLOAT16, list(bf16_tensor.dims)))
        new_initializers.append(bf16_tensor)
        bf16_second = wts_name
    else:
        input_cast_1, input_cast_1_tvis = cast.add_cast_dtype_to_bfloat16_auto(mul.input[1], pass_id, domain, extractor)
        new_nodes.extend(input_cast_1)
        new_tvis.extend(input_cast_1_tvis)
        bf16_second = input_cast_1[0].output[0]

    output_cast, output_cast_tvis = cast.add_cast_bfloat16_to_dtype_auto(mul.output[0], pass_id, domain, extractor)
    new_nodes.extend(output_cast)
    new_tvis.extend(output_cast_tvis)

    elw_mul = onnx.helper.make_node(
        "ELWMUL",
        inputs=[input_cast[0].output[0], bf16_second],
        outputs=[output_cast[0].input[0]],
        name=f"mul_{pass_id}",
        domain=domain,
    )
    prune_config(mul, elw_mul, params)
    lora = params.get_bool_attr("lora", False)
    if lora:
        ryzenai_onnx_utils.matcher.add_attribute(elw_mul, "lora", lora)
    pdi_id = int(params.attributes.get("pdi_id", 0))
    if pdi_id != 0:
        ryzenai_onnx_utils.matcher.add_attribute(elw_mul, "pdi_id", int(pdi_id))
    ryzenai_onnx_utils.matcher.add_attribute(elw_mul, "op_version", params.attributes["mladf_version"])
    enable_ctrl_pkt = params.get_bool_attr("enable_ctrl_pkt", False)
    if enable_ctrl_pkt:
        ryzenai_onnx_utils.matcher.add_attribute(elw_mul, "enable_ctrl_pkt", enable_ctrl_pkt)
    new_nodes.append(elw_mul)

    return new_nodes, new_initializers, new_tvis


PATTERN = ["Mul([?,?], ?)"]
REPLACEMENT = replacement
