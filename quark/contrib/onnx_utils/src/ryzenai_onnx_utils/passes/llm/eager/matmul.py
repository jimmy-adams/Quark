# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass replaces MatMul nodes with a custom op for MatMul.
"""

import numpy as np
import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.passes.llm.cast_replacement import make_bf16_cast_wrapped_node
from ryzenai_onnx_utils.passes.llm.prune_logits import prune_config
from ryzenai_onnx_utils.typing import PassOutputArgs


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    node = subgraph[0]
    domain = params.get_domain(node.op_type)

    dtype = ryzenai_onnx_utils.matcher.get_dtype(node.input[0], extractor)
    # the custom op only supports float16/float inputs right now
    if dtype not in (onnx.TensorProto.FLOAT16, onnx.TensorProto.FLOAT):
        return subgraph, [], None

    pre_cast_nodes: list[onnx.NodeProto] = []
    new_initializers = []
    if dtype != onnx.TensorProto.FLOAT:
        # the MatMul custom op expects the weights to be in FP32 regardless of
        # the input dtype
        if ryzenai_onnx_utils.matcher.is_initializer_or_const(node.input[1], extractor):
            weights = ryzenai_onnx_utils.matcher.get_initializer_or_const(node.input[1], extractor)
            weights_casted = weights.astype(np.float32)
            new_initializers.append(onnx.numpy_helper.from_array(weights_casted, node.input[1]))
            # The wire name is kept — the initializer's tensor content is replaced
            # in new_initializers, so no input renaming is needed.
        else:
            # Insert Cast node before the weights input. node.input[1] is
            # mutated so that make_bf16_cast_wrapped_node picks up the new wire name
            # when it builds the replacement node's input list.
            casted_weights_name = node.input[1] + "_fp32"
            cast_node = onnx.helper.make_node(
                "CastAvx",
                inputs=[node.input[1]],
                outputs=[casted_weights_name],
                to=onnx.TensorProto.FLOAT,
                name=node.name + ".fp32",
            )
            pre_cast_nodes.append(cast_node)
            # Mutate before the helper call so new_node.input[1] == casted_weights_name.
            node.input[1] = casted_weights_name

    # make_bf16_cast_wrapped_node inserts a FP16->BF16 pre-cast on input[0] and a
    # BF16->FP16 post-cast on output[0].
    # node.input[1] may have been mutated above to point to the FP32 weight wire.
    new_node, cast_nodes, tvis = make_bf16_cast_wrapped_node(node, node.op_type, pass_id, domain, extractor)
    prune_config(node, new_node, params)

    return pre_cast_nodes + cast_nodes + [new_node], new_initializers, tvis


REPLACEMENT = replacement
PATTERN = ["MatMul([?,?,?,?], ?)"]
