# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

import logging

import numpy as np
import onnx

import ryzenai_onnx_utils.matcher
import ryzenai_onnx_utils.transform.cast as cast
import ryzenai_onnx_utils.utils
from ryzenai_onnx_utils.strategy_builder import MladfVersion
from ryzenai_onnx_utils.typing import PassOutputArgs

_logger = logging.getLogger(__name__)


def get_seq_len_multi(slrn: onnx.NodeProto, extractor: onnx.utils.Extractor) -> int:
    """
    If there are absorbed reshapes in SLRN, then compute the factor of the reshape
    so it can be handled in the DD operator. This is computed as the quotient of
    the original shape divided by the shape of the weight.

    Args:
        slrn (onnx.NodeProto): Node to process
        extractor (onnx.utils.Extractor): Extractor

    Returns:
        int: sequence length factor
    """
    default_seq_len_multi = 1
    if ryzenai_onnx_utils.matcher.has_attribute(slrn, "ryzenai_absorb_input_reshape_new_shapes"):
        reshaped_shape = ryzenai_onnx_utils.matcher.get_attribute(slrn, "ryzenai_absorb_input_reshape_new_shapes")
        if len(reshaped_shape) < 2:
            _logger.warning(
                f"Unexpected reshaped shape {reshaped_shape} for node {slrn.name}, seq_len_multi may not be accurate"
            )
            return default_seq_len_multi
        seq_dim = reshaped_shape[-2]
        # in this case, the output shape of the reshape directly gives us the factor
        # this value should also be the same as computing it below even if it's an
        # integer
        if isinstance(seq_dim, int):
            return seq_dim

        # input shape may be an integer or [batch, seq*head, wts_dim] in gemma3-4B,
        # assuming the reshape is [0, -1, wts_dim]
        reshaped_shape_in = ryzenai_onnx_utils.matcher.get_shape(slrn.input[0], extractor)
        ssln_weight_shape = ryzenai_onnx_utils.matcher.get_shape(slrn.input[1], extractor)
        in_last = reshaped_shape_in[-1]
        weight_last = ssln_weight_shape[-1]
        if isinstance(in_last, int) and isinstance(weight_last, int):
            return in_last // weight_last
        _logger.warning(
            f"Unexpected input shape {reshaped_shape_in} or weight shape {ssln_weight_shape} for node {slrn.name}, seq_len_multi may not be accurate"
        )
    return default_seq_len_multi


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    domain = params.get_domain("MLADFRMSNORM")
    slrn = subgraph[0]

    new_nodes = []
    new_tvis = []
    eps = onnx.helper.get_node_attr_value(slrn, "epsilon")
    eps_tensor = ryzenai_onnx_utils.utils.float_numpy_to_bfloat_tensor(np.array([eps]), f"eps_{pass_id}")
    op_version = MladfVersion(params.attributes["mladf_version"])
    seq_len_multi = get_seq_len_multi(slrn, extractor)

    input_cast_0, input_cast_0_tvis = cast.add_cast_dtype_to_bfloat16_auto(slrn.input[0], pass_id, domain, extractor)
    new_nodes.extend(input_cast_0)
    new_tvis.extend(input_cast_0_tvis)

    output_cast_1, output_cast_1_tvis = cast.add_cast_bfloat16_to_dtype_auto(slrn.output[0], pass_id, domain, extractor)
    new_nodes.extend(output_cast_1)
    new_tvis.extend(output_cast_1_tvis)

    gamma = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(slrn.input[1], extractor)
    gamma_bf = ryzenai_onnx_utils.utils.float_numpy_to_bfloat_tensor(gamma, slrn.input[1])

    rms_norm = onnx.helper.make_node(
        "MLADFRMSNORM",
        inputs=[input_cast_0[0].output[0], gamma_bf.name, eps_tensor.name],
        outputs=[output_cast_1[0].input[0]],
        name=f"rms_norm_{pass_id}",
        domain=domain,
    )

    pdi_id = int(params.attributes.get("pdi_id", 0))
    if pdi_id != 0:
        ryzenai_onnx_utils.matcher.add_attribute(rms_norm, "pdi_id", int(pdi_id))
    ryzenai_onnx_utils.matcher.add_attribute(rms_norm, "op_version", str(op_version))
    ryzenai_onnx_utils.matcher.add_attribute(rms_norm, "m_x", seq_len_multi)
    enable_ctrl_pkt = params.get_bool_attr("enable_ctrl_pkt", False)
    if enable_ctrl_pkt:
        ryzenai_onnx_utils.matcher.add_attribute(rms_norm, "enable_ctrl_pkt", True)
    new_nodes.append(rms_norm)

    return new_nodes, [eps_tensor, gamma_bf], new_tvis


PATTERN = [
    "SimplifiedLayerNormalization([?,?], ?)",
]
REPLACEMENT = replacement
