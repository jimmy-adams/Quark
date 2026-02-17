# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.


import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.typing import PassOutputArgs


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    reshape_node = subgraph[0]
    qmoe_node = subgraph[1]

    domain = params.get_domain(qmoe_node.op_type)

    # only apply this to QMoE op in the custom domain
    if qmoe_node.domain != domain:
        return subgraph, [], None

    if reshape_node.output[0] != qmoe_node.input[1]:
        return subgraph, [], None

    new_inputs = qmoe_node.input
    new_inputs[1] = reshape_node.input[0]

    new_node = onnx.helper.make_node(
        qmoe_node.op_type,
        inputs=new_inputs,
        outputs=qmoe_node.output,
        name=qmoe_node.name,
        domain=qmoe_node.domain,
    )
    ryzenai_onnx_utils.matcher.copy_attributes(qmoe_node, new_node)

    return [new_node], [], None


PATTERN = [
    ["Reshape([?,?], [a0])", "QMoEBf([?,a0, ?], ?)"],
    ["Reshape([?,?], [a0])", "QMoE([?,a0, ?], ?)"],
]
REPLACEMENT = [replacement] * len(PATTERN)
