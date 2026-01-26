# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass replaces casts auto-inserted by ORT around binary operators like
MatMul and Add.
"""

import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.typing import PassOutputArgs, SubPass


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    op = subgraph[2]

    op.input[0] = subgraph[0].input[0]

    original_dtype = ryzenai_onnx_utils.matcher.get_dtype(subgraph[0].input[0], extractor)

    new_nodes = [op]
    new_initializers = []
    new_tvis = []

    new_dtype = ryzenai_onnx_utils.matcher.get_dtype(subgraph[1].input[0], extractor)
    assert new_dtype == original_dtype
    op.input[1] = subgraph[1].input[0]

    output_dtype = ryzenai_onnx_utils.matcher.get_dtype(subgraph[3].output[0], extractor)
    if output_dtype != original_dtype:
        # if there's an existing cast, ORT seems to keep a redundant cast to and from the same dtype
        # in this case, we need to add back an actual cast to match the input dtypes
        cast_back_node = onnx.helper.make_node(
            "Cast",
            inputs=[op.output[0]],
            outputs=[subgraph[3].output[0]],
        )
        ryzenai_onnx_utils.matcher.add_attribute(cast_back_node, "to", output_dtype)
        new_nodes.append(cast_back_node)
        new_tvis.append(
            onnx.helper.make_tensor_value_info(
                op.output[0],
                original_dtype,
                ryzenai_onnx_utils.matcher.get_shape(subgraph[3].output[0], extractor),
            )
        )
    else:
        op.output[0] = subgraph[3].output[0]

    return new_nodes, new_initializers, new_tvis


PATTERN = [
    SubPass("MatMul", ["Cast(?, a0)", "Cast(?, a1)", "MatMul([a0, a1], a2)", "Cast(a2, ?)"]),
    SubPass("Add", ["Cast(?, a0)", "Cast(?, a1)", "Add([a0, a1], a2)", "Cast(a2, ?)"]),
]
REPLACEMENT = replacement
