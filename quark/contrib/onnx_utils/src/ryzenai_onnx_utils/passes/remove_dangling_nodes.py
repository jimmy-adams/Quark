# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

import logging
from collections.abc import Sequence

import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.passes import global_pass
from ryzenai_onnx_utils.typing import PatternType

_logger = logging.getLogger(__name__)


def _collect_reachable_nodes(
    graph: onnx.GraphProto,
    output_names: Sequence[str],
) -> set[int]:
    """Walk backward from the given outputs and collect indices of nodes on those paths.

    Args:
        graph: ONNX graph whose ``node`` list is indexed.
        output_names: Names of tensors to treat as sinks (typically ``graph.output`` names).

    Returns:
        Indices into ``graph.node`` for every node that lies on a backward path from at
        least one name in ``output_names`` to a graph input or initializer (via producer
        chains). Nodes whose indices are *not* in this set are dangling relative to those
        outputs.
    """
    output_to_producer_idx: dict[str, int] = {}
    for index, node in enumerate(graph.node):
        for output in node.output:
            if output:
                output_to_producer_idx[output] = index

    reachable_node_indices: set[int] = set()
    pending_values = list(output_names)
    while pending_values:
        value_name = pending_values.pop()
        producer_idx = output_to_producer_idx.get(value_name)
        if producer_idx is None or producer_idx in reachable_node_indices:
            continue

        reachable_node_indices.add(producer_idx)
        producer = graph.node[producer_idx]
        pending_values.extend(input_name for input_name in producer.input if input_name)

    return reachable_node_indices


def prune_nodes(extractor: onnx.utils.Extractor, output_names: Sequence[str]) -> bool:
    """Delete nodes not reachable from ``output_names`` (in-place on ``extractor.graph``).

    Args:
        extractor: Holds the graph to mutate.
        output_names: Sink tensor names used for reachability (see ``_collect_reachable_nodes``).

    Returns:
        ``True`` if at least one node was removed; ``False`` if the graph was already
        minimal for those outputs (nothing pruned).
    """
    reachable_node_indices = _collect_reachable_nodes(extractor.graph, output_names)
    nodes_to_prune = [index for index in range(len(extractor.graph.node)) if index not in reachable_node_indices]
    if not nodes_to_prune:
        return False

    for index in sorted(nodes_to_prune, reverse=True):
        node = extractor.graph.node[index]
        _logger.debug("Pruning dangling node: %s of type %s", node.name, node.op_type)
        del extractor.graph.node[index]

    return True


@global_pass
def remove_dangling_nodes(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> None:
    output_names = [x.name for x in extractor.graph.output]
    prune_nodes(extractor, output_names)


PATTERN: PatternType = []
REPLACEMENT = remove_dangling_nodes
