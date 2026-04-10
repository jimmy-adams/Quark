# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass replaces com.microsoft::RotaryEmbedding with com.ryzenai::RotaryEmbedding,
inserting BF16 casts on the data input/output for NPU execution.

The CastAvx nodes follow the standard `.hybrid_llm_0`/`.hybrid_llm_1` naming
convention.  Downstream passes handle them:
  - simplify_casts removes opposing pairs between adjacent EP ops
  - add_cast_attributes absorbs surviving casts at EP/CPU boundaries
  - add_empty_cast_attributes fills [] for ops without attributes
"""

import onnx

import ryzenai_onnx_utils.matcher
import ryzenai_onnx_utils.transform.cast as cast
from ryzenai_onnx_utils.typing import PassOutputArgs


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    rope_node = subgraph[0]
    domain = params.get_domain(rope_node.op_type)

    new_nodes = []
    new_tvis = []

    # BF16 cast on the data input (input 0)
    pre_cast, pre_tvi = cast.add_cast_dtype_to_bfloat16_auto(rope_node.input[0], pass_id, domain, extractor)
    pre_cast[0].name += ".hybrid_llm_0"
    new_nodes.extend(pre_cast)
    new_tvis.extend(pre_tvi)

    # BF16 cast on the output
    post_cast, post_tvi = cast.add_cast_bfloat16_to_dtype_auto(rope_node.output[0], pass_id, domain, extractor)
    post_cast[0].name += ".hybrid_llm_1"
    new_nodes.extend(post_cast)
    new_tvis.extend(post_tvi)

    new_inputs = [
        pre_cast[0].output[0],  # BF16 data
        rope_node.input[1],  # position_ids (pass through)
        rope_node.input[2],  # cos_cache (pass through)
        rope_node.input[3],  # sin_cache (pass through)
    ]
    new_outputs = [post_cast[0].input[0]]

    new_node = onnx.helper.make_node(
        "RotaryEmbedding",
        inputs=new_inputs,
        outputs=new_outputs,
        name=rope_node.name + f"_{pass_id}",
        domain=domain,
    )
    ryzenai_onnx_utils.matcher.copy_attributes(rope_node, new_node)

    new_nodes.append(new_node)

    return new_nodes, [], new_tvis


REPLACEMENT = replacement
PATTERN = [
    "RotaryEmbedding([?,?,?,?], ?)",
]
