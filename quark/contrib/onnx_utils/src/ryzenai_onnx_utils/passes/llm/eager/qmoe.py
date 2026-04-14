# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass replaces the CPU QMoE operator with a custom operator version.
"""

import onnx

import ryzenai_onnx_utils.matcher
import ryzenai_onnx_utils.transform.cast as cast
from ryzenai_onnx_utils.transform.cast import eager_hybrid_precast_suffix
from ryzenai_onnx_utils.typing import PassOutputArgs

from ..cast_replacement import make_bf16_cast_wrapped_node


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    qmoe_node = subgraph[0]
    domain = params.get_domain(qmoe_node.op_type)

    assert len(qmoe_node.input) == 14, f"For QMoE {qmoe_node.name} got {len(qmoe_node.input)} inputs, expected 14"
    assert len(qmoe_node.output) == 1, f"For QMoE {qmoe_node.name} got {len(qmoe_node.output)} outputs"

    router_input_dtype = ryzenai_onnx_utils.matcher.get_dtype(qmoe_node.input[1], extractor)

    router_supported_dtypes = {onnx.TensorProto.FLOAT, onnx.TensorProto.BFLOAT16}

    # make_bf16_cast_wrapped_node handles: input[0] FP16→BF16 and
    # output[0] BF16→FP16, but not input[1] which is conditional on dtype
    new_node, cast_nodes, tvis = make_bf16_cast_wrapped_node(qmoe_node, "QMoE", pass_id, domain, extractor)

    if router_input_dtype not in router_supported_dtypes:
        pre_cast_1, pre_tvi_1 = cast.add_cast_dtype_to_bfloat16_auto(qmoe_node.input[1], pass_id, domain, extractor)
        pre_cast_1[0].name += eager_hybrid_precast_suffix()
        cast_nodes.extend(pre_cast_1)
        tvis.extend(pre_tvi_1)
        new_node.input[1] = pre_cast_1[0].output[0]

    return cast_nodes + [new_node], [], tvis


REPLACEMENT = replacement
PATTERN = [
    "QMoE([?,?], ?)",
]
