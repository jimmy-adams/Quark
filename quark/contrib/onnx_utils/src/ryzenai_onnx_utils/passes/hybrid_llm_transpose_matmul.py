# Copyright (C) 2024 - 2025 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass checks for 2 patterns
  - there is matmul fed by a transpose that is an initializer
  - standalone matmul

Specifically targets lm head that has not been quantized and enable prune logits optimization
"""

import numpy as np
import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.typing import PassOutputArgs


def is_logits_node(output_name: str) -> bool:
    return "logits" in output_name


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    new_nodes = []
    new_initializers = []

    if len(subgraph) == 2:
        transpose = subgraph[0]
        matmul_old = subgraph[1]

        embedding_initializer = ryzenai_onnx_utils.matcher.get_initializers(transpose.input, extractor, False)

        if not embedding_initializer:
            # if there are not any initializers, skip it
            return subgraph, [], None

        embedding = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(embedding_initializer[0].name, extractor)

        embedding_transposed = embedding.transpose().astype(np.float32)
        embedding_transposed = np.ascontiguousarray(embedding_transposed)

        input1_tensor_name = embedding_initializer[0].name + ".transpose.fp32.in1"

        new_initializers.append(
            onnx.helper.make_tensor(
                input1_tensor_name,
                onnx.TensorProto.FLOAT,
                embedding_transposed.shape,
                embedding_transposed.tobytes(),
                True,
            )
        )
    else:
        matmul_old = subgraph[0]

        matmul_initializers = ryzenai_onnx_utils.matcher.get_initializers(matmul_old.input, extractor, False)

        skip_node = (not matmul_initializers) or (not is_logits_node(matmul_old.output[0]))

        if skip_node:
            # if there are not any initializers, skip it
            return subgraph, [], None

        weight_initializer = matmul_initializers[0]

        input1_tensor_name = matmul_old.input[1]

        if weight_initializer.data_type != onnx.TensorProto.FLOAT:
            matmul_weight = ryzenai_onnx_utils.matcher.get_initializer_as_numpy(weight_initializer.name, extractor)
            matmul_weight = matmul_weight.astype(np.float32)

            input1_tensor_name = weight_initializer.name + ".fp32.in1"

            new_initializers.append(
                onnx.helper.make_tensor(
                    input1_tensor_name, onnx.TensorProto.FLOAT, matmul_weight.shape, matmul_weight.tobytes(), True
                )
            )

    domain = params.get_domain(matmul_old.op_type)

    matmul_new = onnx.helper.make_node(
        "MatMul",
        inputs=[matmul_old.input[0], input1_tensor_name],
        outputs=matmul_old.output,
        domain=domain,
        name=matmul_old.name,
    )

    new_nodes = [matmul_new]

    return new_nodes, new_initializers, None


PATTERN = [["Transpose(?, a1)", "MatMul([?, a1], ?)"], ["MatMul([?, ?], ?)"]]
REPLACEMENT = [replacement] * len(PATTERN)
