# Copyright (c) 2024 Advanced Micro Devices, Inc.

import onnx

import ryzenai_onnx_utils.matcher
import ryzenai_onnx_utils.transform.hybrid_llm
from ryzenai_onnx_utils.typing import PassOutputArgs


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    node = subgraph[0]
    domain = params.get_domain(node.op_type)

    k = onnx.helper.get_node_attr_value(node, "o_proj_K")
    n = onnx.helper.get_node_attr_value(node, "o_proj_N")
    block_size = onnx.helper.get_node_attr_value(node, "o_proj_block_size")
    assert len(node.input) == 11, f"Expect 11 inputs for GQO {node.name}, got {len(node.input)}"
    # TODO: pass bias here once normalize_gqa is called for generating hybrid model
    bias_offset = None
    lora = params.get_bool_attr("lora", False)
    # TODO: update input index for o_proj
    if "is_bfp16" in params.attributes:
        ryzenai_onnx_utils.matcher.add_attribute(node, "is_bfp16", params.attributes["is_bfp16"])
    packed_weight_tensor = ryzenai_onnx_utils.transform.hybrid_llm.preprocess_matmulnbits_packed_weights(
        node, 7, extractor, k, n, block_size, bias_offset, lora
    )

    new_inputs = [*node.input, packed_weight_tensor.name]
    new_node = onnx.helper.make_node(
        "GQO",
        inputs=new_inputs,
        outputs=node.output,
        domain=domain,
        name=node.name,
    )
    ryzenai_onnx_utils.matcher.copy_attributes(node, new_node)

    return (
        [new_node],
        [packed_weight_tensor],
        None,
    )


REPLACEMENT = replacement
PATTERN = ["GQO([?,?,?,?,?,?,?,?], [?,?,?])"]
