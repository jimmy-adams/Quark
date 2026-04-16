# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass aims to reduce the computation and tensor memory allocation of the
last layer or the last MatMulNBits node by pruning the last output from seq_len
-> 1.
"""

import onnx

import ryzenai_onnx_utils.matcher
import ryzenai_onnx_utils.strategy_builder as strategy_builder
from ryzenai_onnx_utils.typing import PassOutputArgs, SubPass


def is_logits_node(output_name: str) -> bool:
    return "logits" in output_name


def pruned_tvi(name: str, extractor: onnx.utils.Extractor) -> onnx.ValueInfoProto:
    dtype = ryzenai_onnx_utils.matcher.get_dtype(name, extractor)
    shape = ryzenai_onnx_utils.matcher.get_shape(name, extractor)
    new_shape = [shape[0], 1, shape[2]]

    new_tvi = onnx.helper.make_tensor_value_info(name, dtype, new_shape)

    return new_tvi


def prune_config(node: onnx.NodeProto, new_node: onnx.NodeProto, params: ryzenai_onnx_utils.ReplaceParams) -> None:
    if not ryzenai_onnx_utils.matcher.has_attribute(node, "prune_enable"):
        return
    ryzenai_onnx_utils.matcher.add_attribute(new_node, "prune", 1)
    if "dynamic_shape_list" not in params.attributes:
        return
    padded_dimensions = []
    for val in params.attributes["dynamic_shape_list"]:
        if "sequence_length_padded" in val:
            padded_dimensions.append(val["sequence_length_padded"])
    if padded_dimensions:
        ryzenai_onnx_utils.matcher.add_attribute(new_node, "dynamic_count", len(padded_dimensions))
        ryzenai_onnx_utils.matcher.add_attribute(new_node, "dynamic_shapes", padded_dimensions)


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    prune_last_layer = params.get_bool_attr("prune_logits", False)
    prune_lm_head = "prune_logits" in params.attributes and params.attributes["prune_logits"] == "lmhead"
    prune_logits = prune_last_layer or prune_lm_head
    if not prune_logits:
        return subgraph, [], None

    # Find the lm_head node (last MatMulNBits/MatMul in subgraph)
    lm_head_idx = None
    for idx, node in enumerate(subgraph):
        if node.op_type in ["MatMulNBits", "MatMul", "MatMulNBitsBf"]:
            lm_head_idx = idx

    if lm_head_idx is None:
        return subgraph, [], None

    # Check if lm_head already has prune_enable to avoid re-processing
    if ryzenai_onnx_utils.matcher.has_attribute(subgraph[lm_head_idx], "prune_enable"):
        return subgraph, [], None

    # make sure the last node produces logits
    if not is_logits_node(subgraph[-1].output[0]):
        return subgraph, [], None
    # we're assuming that none of these nodes will remain in their original domain
    # this gets validated in hybrid_llm_prune_validate.py later.
    # lm_head_index+1 to include it in the range
    subgraph_to_add_attr = subgraph[: lm_head_idx + 1] if prune_last_layer else [subgraph[lm_head_idx]]
    mladf_version = params.attributes.get("mladf_version", None)
    assert mladf_version is not None, "mladf_version attribute is required for prune_logits pass"
    # for AIE4, we explicitly prune all the TVIs in the subgraph, especially for prefill fusion.
    # However, for AIE2, we keep [sequence_length_padded] in the shape due to DD fusion limitations.
    if mladf_version == str(strategy_builder.MladfVersion.AIE4_V1):
        subgraph_to_prune = subgraph if prune_last_layer else subgraph[lm_head_idx]
    else:
        # lm_head_index+1 to exclude it from the range
        subgraph_to_prune = subgraph[lm_head_idx + 1 :]

    for node in subgraph_to_add_attr:
        ryzenai_onnx_utils.matcher.add_attribute(node, "prune_enable", 1)

    new_tvis = []
    for index, output_tvi in enumerate(extractor.graph.output):
        if not is_logits_node(output_tvi.name):
            continue
        output_tvi = pruned_tvi(output_tvi.name, extractor)

        extractor.graph.output.remove(extractor.graph.output[index])
        extractor.graph.output.insert(index, output_tvi)

        # output tvis also need to be added to the extractor vimap
        new_tvis.append(output_tvi)

        # AIE4 + prune_last_layer: prune the OUTPUTS of every node in the
        # subgraph so shapes are consistent [batch, 1, dim] from o_proj
        # onwards.  Only outputs are pruned — inputs from outside the
        # subgraph (e.g. FLATMHAMDS output, skip connections) keep their
        # original sequence_length_padded shape.
        # TODO: this can probably be combined with the logic below but it needs
        # some extra handling to maintain consistency
        if mladf_version == str(strategy_builder.MladfVersion.AIE4_V1) and prune_last_layer:
            graph_output_names = {go.name for go in extractor.graph.output}
            pruned_names = set()
            for node in subgraph:
                for name in node.output:
                    if not name or name in graph_output_names or name in pruned_names:
                        continue
                    shape = ryzenai_onnx_utils.matcher.get_shape(name, extractor)
                    if shape is not None and len(shape) == 3 and shape[1] != 1:
                        new_tvis.append(pruned_tvi(name, extractor))
                        pruned_names.add(name)
        # in our current set of models, lmhead may be either directly connected
        # to the output or to one or more downstream nodes (e.g., softcap: Div -> Tanh -> Mul, or Cast).
        # If it's directly connected, then updating the output tvi is sufficient.
        # If not, we may need to create a new tvi for downstream nodes.
        elif subgraph[lm_head_idx].output[0] != output_tvi.name:
            # This handles softcap pattern where all nodes (MatMulNBits, Div, Tanh, Mul) are in subgraph
            for node in subgraph_to_prune:
                # Only process the first input, assuming first input is the one of interest
                input_name = node.input[0]

                # Create pruned tensor value info for this node's output
                new_tvi = pruned_tvi(input_name, extractor)
                new_tvis.append(new_tvi)

            # Also handle downstream nodes NOT in the subgraph (e.g., Cast after lm_head)
            downstream_nodes = ryzenai_onnx_utils.matcher.find_nodes_by_input(
                subgraph[lm_head_idx].output[0], extractor.graph
            )
            # Filter to nodes that are NOT in the matched subgraph pattern
            external_downstream = [n for n in downstream_nodes if n not in subgraph]
            assert len(external_downstream) <= 1, "Unexpected multiple downstream nodes outside of subgraph"
            if external_downstream and external_downstream[0].op_type != "Slice":
                new_tvi = pruned_tvi(subgraph[lm_head_idx].output[0], extractor)
                new_tvis.append(new_tvi)
        break

    return subgraph, [], new_tvis


PATTERN = [
    SubPass(
        "SSMLP",
        [
            "MatMulNBits([?,?,?,?],a1621)",
            "SkipSimplifiedLayerNormalization([?,a1621,?], [a1624,?,?,a1622])",
            "MatMulNBits([a1624,?,?,?],a1629)",
            "MatMulNBits([a1624,?,?,?],a1634)",
            "Sigmoid(a1629,a1635)",
            "Mul([a1629,a1635],a1636)",
            "Mul([a1636,a1634],a1637)",
            "MatMulNBits([a1637,?,?,?,?],a1641)",
            "SkipSimplifiedLayerNormalization([a1622,a1641,?], [a1644])",
            "MatMulNBits([a1644,?,?,?],?)",
        ],
    ),
    SubPass(
        "SSGMLP",
        [
            "MatMulNBits([?,?,?,?],a1)",
            "SimplifiedLayerNormalization([a1,?],a2)",
            "SkipSimplifiedLayerNormalization([?,a2,?],[a5,?,?,a7])",
            "MatMulNBits([a5,?,?,?],a11)",
            "MatMulNBits([a5,?,?,?],a15)",
            "Gelu(a11,a16)",
            "Mul([a16,a15],a17)",
            "MatMulNBits([a17,?,?,?],a21)",
            "SimplifiedLayerNormalization([a21,?],a23)",
            "SkipSimplifiedLayerNormalization([a7,a23,?],[a24])",
            "MatMulNBits([a24,?,?,?],?)",
        ],
    ),
    # this is for AIE4 prefill fusion for gemma2-2b
    SubPass(
        "SSGMLPSoftcap",
        [
            "MatMulNBits([?,?,?,?],a1)",
            "SimplifiedLayerNormalization([a1,?],a2)",
            "SkipSimplifiedLayerNormalization([?,a2,?],[a5])",
            "MatMulNBits([a5,?,?,?],a11)",
            "MatMulNBits([a5,?,?,?],a15)",
            "Gelu(a11,a16)",
            "Mul([a16,a15],a17)",
            "MatMulNBits([a17,?,?,?],a21)",
            "SimplifiedLayerNormalization([a21,?],a23)",
            "SkipSimplifiedLayerNormalization([?,a23,?],[a24])",
            "MatMulNBits([a24,?,?,?],a25)",
            "Div([a25,?],a26)",
            "Tanh(a26,a27)",
            "Mul([a27,?],?)",
        ],
    ),
    SubPass(
        "MatMulNBitsSoftcap",
        [
            "MatMulNBits([?,?,?],a1)",
            "Div([a1,?],a2)",
            "Tanh(a2,a3)",
            "Mul([a3,?],?)",
        ],
    ),
    SubPass("MatMulNBits", ["MatMulNBits(?, ?)"]),
    SubPass("MatMulNBitsBf", ["MatMulNBitsBf(?, ?)"]),
    SubPass("MatMul", ["MatMul(?, ?)"]),
]
REPLACEMENT = replacement
