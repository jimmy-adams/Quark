# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Inline Loop subgraphs into the main graph for single-iteration Loops.

When num_images=1, each Loop in the Qwen3 vision model has trip_count=1.
This pass inlines the Loop body nodes directly into the main graph,
eliminating the Loop overhead and making all ops (including MHA) visible
for downstream passes and partitioning.
"""

from __future__ import annotations

import numpy as np
import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.passes import global_pass


def _get_num_images(graph: onnx.GraphProto) -> int | None:
    """Return the fixed num_images dimension from image_grid_thw, or None if dynamic."""
    for gi in graph.input:
        if gi.name == "image_grid_thw":
            shape = gi.type.tensor_type.shape
            if shape and len(shape.dim) >= 1 and shape.dim[0].dim_value > 0:
                return shape.dim[0].dim_value
    return None


def _inline_loop(
    loop_node: onnx.NodeProto,
    graph: onnx.GraphProto,
    loop_index: int,
) -> list[onnx.NodeProto]:
    """Inline a single Loop node's body into the main graph.

    Returns the list of new nodes to insert (replacing the Loop node).
    """
    body = None
    for attr in loop_node.attribute:
        if attr.name == "body":
            body = attr.g
            break
    if body is None:
        return [loop_node]

    # Body inputs: [i, cond_in, v_carried...]
    # Body outputs: [cond_out, v_next...]
    # Loop inputs: [trip_count, cond_init, v_initial...]
    # Loop outputs: [v_final...]
    body_iter_name = body.input[0].name  # "i"
    body_cond_name = body.input[1].name  # "cond_in"

    # Map body carried-state input -> Loop's initial value input
    carried_map = {}
    for k in range(2, len(body.input)):
        body_carried_name = body.input[k].name
        loop_initial_name = loop_node.input[k]
        carried_map[body_carried_name] = loop_initial_name

    # Map body carried-state output -> Loop's output
    output_map = {}
    for k in range(1, len(body.output)):
        body_out_name = body.output[k].name
        loop_out_name = loop_node.output[k - 1]
        output_map[body_out_name] = loop_out_name

    # Create a Constant node for i=0 (int64 scalar)
    i_const_name = f"inline_loop_{loop_index}_i_zero"
    i_const_node = onnx.helper.make_node(
        "Constant",
        inputs=[],
        outputs=[i_const_name],
        name=f"inline_loop_{loop_index}_const_i",
        value=onnx.numpy_helper.from_array(np.int64(0), name=i_const_name),
    )

    # Build input name mapping
    input_map = {
        body_iter_name: i_const_name,
    }
    input_map.update(carried_map)

    new_nodes = [i_const_node]

    for node in body.node:
        # Skip Identity(cond_in -> cond_out) — not needed after inlining
        if node.op_type == "Identity" and node.input[0] == body_cond_name:
            continue

        new_node = onnx.NodeProto()
        new_node.CopyFrom(node)

        # Remap inputs
        for idx, inp in enumerate(new_node.input):
            if inp in input_map:
                new_node.input[idx] = input_map[inp]

        # Remap outputs (carried state outputs -> Loop outputs)
        for idx, out in enumerate(new_node.output):
            if out in output_map:
                new_node.output[idx] = output_map[out]

        new_nodes.append(new_node)

    return new_nodes


def _copy_loop_value_info(
    graph: onnx.GraphProto,
    loop_nodes: list[tuple[int, onnx.NodeProto]],
) -> None:
    """Copy value_info entries from Loop bodies into the main graph."""
    existing = {vi.name for vi in graph.value_info}
    bodies = [attr.g for _, node in loop_nodes for attr in node.attribute if attr.name == "body"]
    for body in bodies:
        for vi in body.value_info:
            if vi.name not in existing:
                new_vi = onnx.ValueInfoProto()
                new_vi.CopyFrom(vi)
                graph.value_info.append(new_vi)
                existing.add(vi.name)


@global_pass
def replacement(
    extractor: onnx.utils.Extractor,
    _pass_id: str,
    _subgraph: list[onnx.NodeProto],
    _params: ryzenai_onnx_utils.ReplaceParams,
) -> None:
    """Inline all single-iteration Loop nodes into the main graph.

    This function processes Loop nodes in the ONNX graph and inlines their body
    directly into the main graph, eliminating Loop overhead for single-iteration cases.

    Args:
        extractor: ONNX Extractor containing the graph to modify.
        pass_id: Identifier for this pass (unused).
        subgraph: List of nodes in the subgraph (unused).
        params: Parameters for the replacement pass.

    Returns:
        None: The function modifies the graph in-place.
    """
    graph = extractor.graph
    loop_nodes = [(i, n) for i, n in enumerate(graph.node) if n.op_type == "Loop"]

    if not loop_nodes:
        return

    # trip_count = num_images (derived from image_grid_thw first dim).
    # Only inline when num_images is fixed to 1.
    num_images = _get_num_images(graph)
    if num_images is None:
        return
    if num_images != 1:
        return

    # Process in reverse order to maintain correct indices
    for loop_idx, (node_index, loop_node) in enumerate(reversed(loop_nodes)):
        new_nodes = _inline_loop(loop_node, graph, loop_idx)

        # Remove the Loop node and insert new nodes at its position
        del graph.node[node_index]
        for j, new_node in enumerate(new_nodes):
            graph.node.insert(node_index + j, new_node)

    # Copy body value_info to main graph for shape info
    _copy_loop_value_info(graph, loop_nodes)


PATTERN = []
REPLACEMENT = replacement
