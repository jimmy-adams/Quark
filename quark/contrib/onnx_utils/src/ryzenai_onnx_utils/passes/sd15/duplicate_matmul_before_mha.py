# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.


import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.typing import PassOutputArgs


# there are two MHAs sharing the same matmul output in SSD-1B
# causing sd15.mha_to_sd_mha_with_gemm_trans behaves wrongly
# duplicate such matmul thus each MHA has distinct matmuls as predecessor‌s
def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    matmul = subgraph[0]
    output_nodes = ryzenai_onnx_utils.matcher.find_nodes_by_input(matmul.output[0], extractor.graph)
    if len(output_nodes) <= 1 or any(node.op_type != "MultiHeadAttention" for node in output_nodes):
        return subgraph, [], None

    matmul_out_shape = ryzenai_onnx_utils.matcher.get_shape(matmul.output[0], extractor)
    matmul_out_dtype = ryzenai_onnx_utils.matcher.get_dtype(matmul.output[0], extractor)
    tvis: list[onnx.ValueInfoProto] = []
    initializers: list[onnx.TensorProto] = []
    new_nodes: list[onnx.NodeProto] = []

    for i in range(len(output_nodes)):
        postfix = "_duplicate_" + str(i)
        new_matmul = onnx.helper.make_node(
            "MatMul",
            inputs=matmul.input,
            outputs=[matmul.output[0] + postfix],
            name=matmul.name + postfix,
            domain=matmul.domain,
        )
        ryzenai_onnx_utils.matcher.copy_attributes(matmul, new_matmul)
        new_nodes.append(new_matmul)
        new_matmul_out_tvi = onnx.helper.make_tensor_value_info(
            new_matmul.output[0],
            matmul_out_dtype,
            matmul_out_shape,
        )
        tvis.append(new_matmul_out_tvi)
        mha = output_nodes[i]
        for j in range(len(mha.input)):
            if mha.input[j] == matmul.output[0]:
                mha.input[j] = new_matmul.output[0]
                break

    return new_nodes, initializers, tvis


PATTERN = [
    "MatMul([?, ?], ?)",
]

REPLACEMENT = replacement
