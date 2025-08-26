# Copyright (c) 2025 Advanced Micro Devices, Inc.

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
    allow_unsupported = params.get_bool_attr("allow_unsupported", False)
    if "is_bfp16" in params.attributes:
        ryzenai_onnx_utils.matcher.add_attribute(node, "is_bfp16", params.attributes["is_bfp16"])

    new_initializers: list[onnx.TensorProto] = []
    packed_weight_tensor = None
    try:
        packed_weight_tensor = ryzenai_onnx_utils.transform.hybrid_llm.preprocess_matmulnbits_packed_weights(
            node, 1, extractor, k, n, block_size, bias_offset, lora
        )
    except RuntimeError:
        if not allow_unsupported:
            raise
        print(f"Skip packing weights for {node.name}")

        matmul_node = onnx.helper.make_node(
            "MatMulNBitsBf",
            inputs=node.input,
            outputs=node.output,
            domain=domain,
            name=node.name,
        )
        ryzenai_onnx_utils.matcher.copy_attributes(node, matmul_node)
        ryzenai_onnx_utils.matcher.add_attribute(matmul_node, "npu_unsupported", 1)

        return [matmul_node], new_initializers, None

    # make weights/scale/zp/bias empty to avoid 2 sets
    new_inputs = [node.input[0]]
    new_initializers.append(packed_weight_tensor)
    for i in range(1, 5):
        dtype = ryzenai_onnx_utils.matcher.get_dtype(node.input[i], extractor)
        new_name = node.input[i] + ".empty"
        new_initializers.append(onnx.helper.make_tensor(new_name, dtype, [0], []))
        new_inputs.append(new_name)

    new_inputs.append(packed_weight_tensor.name)
    matmul_node = onnx.helper.make_node(
        "MatMulNBitsBf",
        inputs=new_inputs,
        outputs=node.output,
        domain=domain,
        name=node.name,
    )
    ryzenai_onnx_utils.matcher.copy_attributes(node, matmul_node)

    return [matmul_node], new_initializers, None


REPLACEMENT = replacement
PATTERN = ["MatMulNBits([?,?,?,?,?], ?)"]
