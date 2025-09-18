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

    if node.domain != domain:
        return subgraph, [], None

    assert len(node.input) == 5

    k = onnx.helper.get_node_attr_value(node, "K")
    n = onnx.helper.get_node_attr_value(node, "N")
    block_size = onnx.helper.get_node_attr_value(node, "block_size")
    bias_offset = 3

    lora = params.get_bool_attr("lora", False)
    try:
        packed_weight_tensor, hash_val = ryzenai_onnx_utils.transform.hybrid_llm.preprocess_matmulnbits_packed_weights(
            node, 1, extractor, k, n, block_size, bias_offset, lora
        )
        new_initializers = [packed_weight_tensor]
    except RuntimeError:
        # shape may be unsupported, revert back to CPU MatMulNBits
        matmul_node = onnx.helper.make_node(
            "MatMulNBits",
            # add empty group idx to align with CPU spec
            inputs=[*node.input[:4], "", *node.input[4:]],
            outputs=node.output,
            domain="com.microsoft",
            name=node.name,
        )
        ryzenai_onnx_utils.matcher.copy_attributes(node, matmul_node)
        return [matmul_node], [], None

    npu_only = params.get_bool_attr("npu_only", False)
    if npu_only:
        new_inputs = [node.input[0]]
        for i in range(1, 5):
            dtype = ryzenai_onnx_utils.matcher.get_dtype(node.input[i], extractor)
            new_name = node.input[i] + ".empty"
            new_initializers.append(onnx.helper.make_tensor(new_name, dtype, [0], []))
            new_inputs.append(new_name)

        new_inputs.append(packed_weight_tensor.name)
        op_type = "MatMulNBitsBf"

    else:
        new_inputs = [*node.input, packed_weight_tensor.name]
        op_type = node.op_type
    matmul_node = onnx.helper.make_node(
        op_type,
        inputs=new_inputs,
        outputs=node.output,
        domain=domain,
        name=node.name,
    )
    ryzenai_onnx_utils.matcher.copy_attributes(node, matmul_node)
    if "model_hash" in params.attributes:
        ryzenai_onnx_utils.matcher.add_attribute(matmul_node, "wts_hash", hash_val)
        ryzenai_onnx_utils.matcher.add_attribute(matmul_node, "model_hash", params.attributes["model_hash"])
    if "is_bfp16" in params.attributes:
        ryzenai_onnx_utils.matcher.add_attribute(matmul_node, "is_bfp16", params.attributes["is_bfp16"])

    return [matmul_node], new_initializers, None


REPLACEMENT = [replacement] * 2
PATTERN = [["MatMulNBits([?,?,?,?,?], ?)"], ["MladfMatMul([?,?,?,?,?], ?)"]]
