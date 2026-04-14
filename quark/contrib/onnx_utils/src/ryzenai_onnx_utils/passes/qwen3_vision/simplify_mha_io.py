# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Simplify redundant node chains around inlined MultiHeadAttention nodes.

After inline_loops + matmul_add_to_gemm + ORT optimization, each MHA has:

Input (Q/K/V):  ... -> Reshape [1,S,1024] -> Slice(start,end,axis=1) -> MHA
  The Slice is from the inlined Loop body (single iteration, slices full range).
  Simplify: bypass Slice, connect Reshape output directly to MHA.

Output:  MHA -> Concat(Slice[0:0], mha_out) -> Reshape [1,S,16,64] -> Reshape [S,1024]
  The Concat prepends an empty Slice (loop carry state init) to MHA output.
  Simplify: remove Concat+Slice[0:0], merge double Reshape into single Reshape.
  Result:  MHA -> Reshape [S,1024]
"""

from __future__ import annotations

from collections import defaultdict

import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.passes import global_pass


def _build_maps(
    graph: onnx.GraphProto,
) -> tuple[dict[str, onnx.NodeProto], dict[str, list[onnx.NodeProto]]]:
    """Build mappings for node outputs and consumers.

    Args:
        graph: The ONNX graph to analyze.

    Returns:
        A tuple of two dictionaries:
        - node_by_output: Maps output names to the nodes that produce them.
        - consumers: Maps input names to the lists of nodes that consume them.
    """
    """Build producer-by-output and consumers-by-input lookup maps."""
    node_by_output: dict[str, onnx.NodeProto] = {}
    for n in graph.node:
        for o in n.output:
            node_by_output[o] = n

    consumers: dict[str, list[onnx.NodeProto]] = defaultdict(list)
    for n in graph.node:
        for inp in n.input:
            consumers[inp].append(n)

    return node_by_output, consumers


def _simplify_input_slices(
    mha: onnx.NodeProto,
    node_by_output: dict[str, onnx.NodeProto],
    consumers: dict[str, list[onnx.NodeProto]],
    nodes_to_remove: set[int],
) -> None:
    """Remove Slice nodes from MHA Q/K/V inputs.

    Pattern:  Reshape [1,S,1024] -> Slice(start,end,axis=1) -> MHA
    Result:   Reshape [1,S,1024] -> MHA
    """
    for inp_idx in range(3):
        mha_inp = mha.input[inp_idx]
        slice_node = node_by_output.get(mha_inp)
        if not slice_node or slice_node.op_type != "Slice":
            continue

        # The Slice should have single consumer (this MHA)
        if len(consumers[slice_node.output[0]]) != 1:
            continue

        # Bypass Slice: connect Reshape output directly to MHA
        reshape_out = slice_node.input[0]
        mha.input[inp_idx] = reshape_out
        nodes_to_remove.add(id(slice_node))


def _simplify_output(
    mha: onnx.NodeProto,
    node_by_output: dict[str, onnx.NodeProto],
    consumers: dict[str, list[onnx.NodeProto]],
    nodes_to_remove: set[int],
) -> None:
    """Remove Concat(empty, mha_out) + merge double Reshape after MHA.

    Pattern:  MHA -> Concat(Slice[0:0], mha_out) -> Reshape1 [1,S,16,64] -> Reshape2 [S,1024]
    Result:   MHA -> Reshape2 [S,1024]  (Reshape2 takes mha_out directly)
    """
    mha_out = mha.output[0]
    mha_consumers = consumers.get(mha_out, [])

    # Find Concat consumer of MHA output
    concat_node = None
    for c in mha_consumers:
        if c.op_type == "Concat":
            concat_node = c
            break

    if concat_node is not None and len(concat_node.input) == 2 and concat_node.input[1] == mha_out:
        empty_name = concat_node.input[0]
        empty_slice = node_by_output.get(empty_name)

        # Verify it's a Slice[0:0] (start == end) with single consumer
        if (
            empty_slice
            and empty_slice.op_type == "Slice"
            and empty_slice.input[1] == empty_slice.input[2]
            and len(consumers[empty_name]) == 1
        ):
            # Also check the Reshape feeding the empty Slice
            empty_reshape = node_by_output.get(empty_slice.input[0])
            if empty_reshape and empty_reshape.op_type == "Reshape" and len(consumers[empty_reshape.output[0]]) == 1:
                nodes_to_remove.add(id(empty_reshape))

            nodes_to_remove.add(id(empty_slice))
            nodes_to_remove.add(id(concat_node))

            # Rewire: find what consumes Concat output, point to mha_out
            concat_out = concat_node.output[0]
            for consumer in consumers.get(concat_out, []):
                for idx, inp in enumerate(consumer.input):
                    if inp == concat_out:
                        consumer.input[idx] = mha_out

    # Collect live consumers of mha_out, including rewired ones from Concat removal
    all_mha_consumers = [n for n in consumers.get(mha_out, []) if id(n) not in nodes_to_remove]
    if concat_node is not None and id(concat_node) in nodes_to_remove:
        concat_out = concat_node.output[0]
        for n in consumers.get(concat_out, []):
            if id(n) not in nodes_to_remove:
                all_mha_consumers.append(n)

    reshape1 = None
    for c in all_mha_consumers:
        if c.op_type == "Reshape":
            reshape1 = c
            break
    if reshape1 is None:
        return

    # Reshape1 should have single consumer which is Reshape2
    reshape1_consumers = consumers.get(reshape1.output[0], [])
    if len(reshape1_consumers) != 1 or reshape1_consumers[0].op_type != "Reshape":
        return

    reshape2 = reshape1_consumers[0]

    # Rewire Reshape2 to take MHA output directly
    reshape2.input[0] = mha_out
    nodes_to_remove.add(id(reshape1))

    # Remove Shape node feeding Reshape1's shape input if it becomes dead
    shape_input_name = reshape1.input[1]
    shape_node = node_by_output.get(shape_input_name)
    if shape_node and shape_node.op_type == "Shape":
        shape_consumers = consumers.get(shape_node.output[0], [])
        if len(shape_consumers) == 1 and shape_consumers[0] is reshape1:
            nodes_to_remove.add(id(shape_node))


def _simplify_value_reshapes(
    mha: onnx.NodeProto,
    node_by_output: dict[str, onnx.NodeProto],
    consumers: dict[str, list[onnx.NodeProto]],
    nodes_to_remove: set[int],
) -> None:
    """Remove redundant Reshape-Unsqueeze-Reshape chain on MHA value input.

    Pattern:  Add(bias) [1,S,1024] -> Reshape [S,H,D] -> Unsqueeze [1,S,H,D] -> Reshape [1,S,1024] -> MHA
    Result:   Add(bias) [1,S,1024] -> MHA
    """
    value_inp = mha.input[2]
    reshape2 = node_by_output.get(value_inp)
    if not reshape2 or reshape2.op_type != "Reshape":
        return

    unsqueeze = node_by_output.get(reshape2.input[0])
    if not unsqueeze or unsqueeze.op_type != "Unsqueeze":
        return

    reshape1 = node_by_output.get(unsqueeze.input[0])
    if not reshape1 or reshape1.op_type != "Reshape":
        return

    # Verify each node in the chain has no live consumers outside the chain
    chain_ids = {id(reshape1), id(unsqueeze), id(reshape2)}
    for node in [reshape1, unsqueeze, reshape2]:
        for c in consumers[node.output[0]]:
            if id(c) not in nodes_to_remove and id(c) not in chain_ids:
                return

    # Bypass: connect Add output directly to MHA value input
    mha.input[2] = reshape1.input[0]
    nodes_to_remove.add(id(reshape1))
    nodes_to_remove.add(id(unsqueeze))
    nodes_to_remove.add(id(reshape2))


@global_pass
def replacement(
    extractor: onnx.utils.Extractor,
    _pass_id: str,
    _subgraph: list[onnx.NodeProto],
    _params: ryzenai_onnx_utils.ReplaceParams,
) -> None:
    """Simplify redundant Slice, Concat, and Reshape chains around MHA nodes."""
    graph = extractor.graph
    mha_nodes = [n for n in graph.node if n.op_type == "MultiHeadAttention"]

    if not mha_nodes:
        return

    node_by_output, consumers = _build_maps(graph)
    nodes_to_remove: set[int] = set()

    for mha in mha_nodes:
        _simplify_input_slices(mha, node_by_output, consumers, nodes_to_remove)
        _simplify_output(mha, node_by_output, consumers, nodes_to_remove)
        _simplify_value_reshapes(mha, node_by_output, consumers, nodes_to_remove)

    if not nodes_to_remove:
        return

    remaining = [n for n in graph.node if id(n) not in nodes_to_remove]
    del graph.node[:]
    graph.node.extend(remaining)


PATTERN = []
REPLACEMENT = replacement
