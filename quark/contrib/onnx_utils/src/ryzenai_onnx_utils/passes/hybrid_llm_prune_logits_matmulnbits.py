# Copyright (c) 2025 Advanced Micro Devices, Inc.

"""
This pass aims to reduce the computation and tensor memory allocation of the
last MatMulNBits node (lm_head) in LLMs by pruning the last output from seq_len
-> 1.
"""

import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.typing import PassOutputArgs


def is_logits_node(output_name: str) -> bool:
    return "logits" in output_name


def pruned_tvi(name: str, extractor: onnx.utils.Extractor) -> onnx.ValueInfoProto:
    dtype = ryzenai_onnx_utils.matcher.get_dtype(name, extractor)
    shape = ryzenai_onnx_utils.matcher.get_shape(name, extractor)
    new_shape = [shape[0], 1, shape[2]]

    new_tvi = onnx.helper.make_tensor_value_info(name, dtype, new_shape)

    return new_tvi


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    matmul = subgraph[0]

    prune_last_layer = params.get_bool_attr("prune_logits", False)
    prune_logits = prune_last_layer or params.attributes["prune_logits"] == "lmhead"

    if not prune_logits:
        return [matmul], [], None

    # make sure lm_head is the last node
    if not is_logits_node(matmul.output[0]):
        return [matmul], [], None

    new_tvi = pruned_tvi(matmul.output[0], extractor)
    extractor.graph.output.remove(extractor.graph.output[0])
    extractor.graph.output.insert(0, new_tvi)

    ryzenai_onnx_utils.matcher.add_attribute(matmul, "prune", 1)

    return [matmul], [], None


PATTERN = [
    ["MatMulNBits(?, ?)"],
    ["MatMulNBitsBf(?, ?)"],
]
REPLACEMENT = [replacement] * len(PATTERN)
