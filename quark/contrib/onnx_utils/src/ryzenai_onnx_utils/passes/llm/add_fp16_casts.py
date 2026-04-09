# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass attempts to normalize outputs for operators that might be operating in
mixed precisions in a primiarily FP16 graph by adding explicit casts around
outputs. This works in conjunction with hybrid_llm_absorb_transformation_ops so
that it can absorb any inserted casts into the compute operators.
"""

import logging

import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.passes import global_pass
from ryzenai_onnx_utils.transform.cast import add_redundant_casts, add_redundant_output_casts
from ryzenai_onnx_utils.typing import PatternType

_logger = logging.getLogger(__name__)

INPUT_INDICES = {
    "Add": [0, 1],
    "Div": [0, 1],
    "GroupQueryAttention": [0, 1, 2],
    "MatMulNBits": [0],
    "Mul": [0, 1],
    "Pow": [0, 1],
    "QMoE": [1],
    "QMoEBf": [1],
    "RotaryEmbedding": [0],
    "Sigmoid": [0],
    "SimplifiedLayerNormalization": [0],
    "SkipSimplifiedLayerNormalization": [0, 1],
    "Sqrt": [0],
    "Sum": [0, 1],  # sum technically has variadic inputs
    "Tanh": [0],
}

OUTPUT_INDICES = {
    "Add": [0],
    "Div": [0],
    "GroupQueryAttention": [0],
    "MatMulNBits": [0],
    "Mul": [0],
    "Pow": [0],
    "RotaryEmbedding": [0],
    "Sigmoid": [0],
    "SimplifiedLayerNormalization": [0],
    "SkipSimplifiedLayerNormalization": [0, 3],
    "Sqrt": [0],
    "Sum": [0],
    "Tanh": [0],
}

AUTO_INSERTED_CAST_PREFIX = "InsertedPrecisionFreeCast_"


def is_model_fp16(extractor: onnx.utils.Extractor) -> bool:
    """
    Check if the model primarily uses FP16 data type.
    """
    dtype_counts = {}
    for node in extractor.graph.node:
        for op_type, out_idxs in OUTPUT_INDICES.items():
            if node.op_type == op_type:
                for idx in out_idxs:
                    # intentionally ignore auto-inserted casts to avoid skewing the count
                    if idx < len(node.output) and not node.output[idx].startswith(AUTO_INSERTED_CAST_PREFIX):
                        dtype = ryzenai_onnx_utils.matcher.get_dtype(node.output[idx], extractor)
                        dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1

    # Heuristically determine if the model is primarily FP16
    if not dtype_counts:
        return False
    most_common_dtype = max(dtype_counts, key=dtype_counts.get)
    return most_common_dtype == onnx.TensorProto.FLOAT16


@global_pass
def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> None:
    if not is_model_fp16(extractor):
        _logger.debug("Skipping pass as model is not primarily FP16 already")
        return

    prefix = params.attributes.get("local_prefix", "")

    all_new_nodes = []
    all_new_tvis = []
    input_casts: set[str] = set()
    for node_idx, node in enumerate(extractor.graph.node):
        if node.op_type not in OUTPUT_INDICES:
            continue
        out_idxs = OUTPUT_INDICES[node.op_type]
        for out_idx in out_idxs:
            if out_idx >= len(node.output):
                continue
            output_name = node.output[out_idx]
            if prefix and not output_name.startswith(prefix):
                continue
            dtype = ryzenai_onnx_utils.matcher.get_dtype(output_name, extractor)
            if dtype == onnx.TensorProto.FLOAT16:
                continue
            child_nodes = ryzenai_onnx_utils.matcher.find_nodes_by_input(output_name, extractor.graph)
            has_child_cast = any(child.op_type in ["Cast", "CastAvx"] for child in child_nodes)
            if not child_nodes or has_child_cast:
                continue
            new_nodes, new_tvis = add_redundant_output_casts(output_name, onnx.TensorProto.FLOAT16, extractor)
            node.output[out_idx] = new_nodes[0].input[0]

            all_new_nodes.extend(new_nodes)
            all_new_tvis.extend(new_tvis)

        in_idxs = INPUT_INDICES.get(node.op_type, [])
        for in_idx in in_idxs:
            if in_idx >= len(node.input):
                continue
            input_name = node.input[in_idx]
            # for inputs, we can't add "output" casts so we have to add on the
            # input side of this node instead. Otherwise, we can rely on the
            # output casts added above.
            if not ryzenai_onnx_utils.matcher.is_input_edge(input_name, extractor.graph):
                continue
            dtype = ryzenai_onnx_utils.matcher.get_dtype(input_name, extractor)
            if dtype == onnx.TensorProto.FLOAT16:
                continue
            # need to replace with manually defined name to ensure uniqueness
            new_input_name = input_name + f"_cast_fp16_{node_idx}_{in_idx}"
            new_nodes, new_tvis = add_redundant_casts(
                0, input_name, new_input_name, onnx.TensorProto.FLOAT16, extractor
            )
            all_new_nodes.extend(new_nodes)
            all_new_tvis.extend(new_tvis)
            input_casts.add(new_input_name)
            node.input[in_idx] = new_input_name

    extractor.graph.node.extend(all_new_nodes)
    ryzenai_onnx_utils.matcher.replace_tvis(all_new_tvis, extractor)


PATTERN: PatternType = []
REPLACEMENT = replacement
