# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass removes existing pruning logic from the model that may be present to
normalize the graph for our passes that add pruning logic as needed.
"""

import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.typing import PassOutputArgs

from .prune_logits import is_logits_node


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    if not is_logits_node(subgraph[-1].output[0]):
        return subgraph, [], None

    slice_node = subgraph[0]
    matmul = subgraph[-1]
    matmul.input[0] = slice_node.input[0]

    if ryzenai_onnx_utils.matcher.is_output_edge(matmul.output[0], extractor.graph):
        for index, output_tvi in enumerate(extractor.graph.output):
            if output_tvi.name != matmul.output[0]:
                continue
            input_shape = ryzenai_onnx_utils.matcher.get_shape(slice_node.input[0], extractor)
            output_shape = ryzenai_onnx_utils.matcher.get_shape(matmul.output[0], extractor)
            assert len(input_shape) == len(output_shape)
            assert len(input_shape) == 3, f"Expected 3D input and output shapes, got {len(input_shape)}D"
            # preserve the sequence_length dim from the input
            new_shape = [output_shape[0], input_shape[1], output_shape[2]]

            output_tvi = ryzenai_onnx_utils.matcher.build_tvi(matmul.output[0], extractor, shape=new_shape)

            extractor.graph.output.remove(extractor.graph.output[index])
            extractor.graph.output.insert(index, output_tvi)
            break

    return [matmul], [], None


PATTERN = [
    "Slice([?,?,?,?], a0)",
    "MatMulNBits([a0,?,?,?,?], [?])",
]
REPLACEMENT = replacement
