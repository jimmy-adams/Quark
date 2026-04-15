# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Wire ``sequence_length`` (derived from ``input_ids``) to SSMLP nodes.

DD runtime needs the true (unpadded) sequence length at SSMLP nodes for
dynamic-shape prefill.  This global pass does the following for every
``lm_head`` in the graph:

  1. Walk backwards from ``lm_head`` to find the nearest SSMLP.
  2. Create ``Shape(input_ids) → sequence_length`` if it doesn't already
     exist.
  3. Insert ``sequence_length`` at SSMLP input index 2.
"""

import logging

import onnx

import ryzenai_onnx_utils.matcher
import ryzenai_onnx_utils.transform.hybrid_llm as hybrid_llm
from ryzenai_onnx_utils.passes import global_pass
from ryzenai_onnx_utils.typing import PatternType, ReplaceParams

_logger = logging.getLogger(__name__)

_SSMLP_OPS = frozenset({"SSMLP"})
_MATMUL_OPS = frozenset({"MatMulNBits", "MladfMatMul", "MatMul", "MatMulNBitsBf"})
_SEQ_NAME = "sequence_length"
_SSMLP_SEQ_IDX = 2  # SSMLP inputs: [act0, act1, seq_len, epsilon, ...]


def _producer(tensor: str, graph: onnx.GraphProto) -> onnx.NodeProto | None:
    nodes = ryzenai_onnx_utils.matcher.find_nodes_by_output(tensor, graph)
    return nodes[0] if nodes else None


def _find_ssmlp_before(lmhead: onnx.NodeProto, graph: onnx.GraphProto) -> onnx.NodeProto | None:
    """Follow ``input[0]`` edges backwards from *lmhead* to the first SSMLP.

    ONNX graphs are DAGs, so this traversal always terminates.
    """
    if not lmhead.input:
        return None
    tensor = lmhead.input[0]
    while True:
        node = _producer(tensor, graph)
        if node is None or not node.input:
            return None
        if node.op_type in _SSMLP_OPS:
            return node
        tensor = node.input[0]


def _is_lm_head(node: onnx.NodeProto, graph: onnx.GraphProto) -> bool:
    if node.op_type not in _MATMUL_OPS or not node.output:
        return False
    name_lower = (node.name or "").lower()
    out = node.output[0]
    if "lm_head" in name_lower or "lm.head" in name_lower or "lm_head" in out:
        return True
    return ryzenai_onnx_utils.matcher.is_output_edge(out, graph) and "logits" in out


def _is_seq_input(name: str) -> bool:
    return name == _SEQ_NAME or name.endswith("_seq_len_input_ids")


def _already_wired(ssmlp: onnx.NodeProto) -> bool:
    return (
        len(ssmlp.input) > _SSMLP_SEQ_IDX
        and ssmlp.input[_SSMLP_SEQ_IDX] == _SEQ_NAME
        and sum(1 for x in ssmlp.input if _is_seq_input(x)) == 1
    )


def _wire(ssmlp: onnx.NodeProto) -> None:
    """Insert ``sequence_length`` at SSMLP input index 2."""
    inputs = [x for x in ssmlp.input if not _is_seq_input(x)]
    inputs.insert(min(_SSMLP_SEQ_IDX, len(inputs)), _SEQ_NAME)
    ssmlp.ClearField("input")
    ssmlp.input.extend(inputs)


def _ensure_seq_node(
    extractor: onnx.utils.Extractor,
    graph: onnx.GraphProto,
    pass_id: str,
    input_ids: str,
    start: int,
    end: int,
) -> None:
    """Create ``Shape(input_ids) → sequence_length`` if it doesn't exist."""
    vimap = getattr(extractor, "vimap", None)
    if isinstance(vimap, dict) and _SEQ_NAME in vimap:
        return

    tvi = onnx.helper.make_tensor_value_info(_SEQ_NAME, onnx.TensorProto.INT64, (1,))

    if not any(_SEQ_NAME in n.output for n in graph.node):
        graph.node.append(
            onnx.helper.make_node(
                "Shape",
                inputs=[input_ids],
                outputs=[_SEQ_NAME],
                start=start,
                end=end,
                name=f"shape_{_SEQ_NAME}_{pass_id}",
            )
        )

    graph.value_info.append(tvi)
    if isinstance(vimap, dict):
        vimap[_SEQ_NAME] = tvi


@global_pass
def wire_ssmlp_dynamic_sequence_input(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ReplaceParams,
) -> None:
    del subgraph

    try:
        input_ids = hybrid_llm.get_input_ids_name(extractor.graph, params.attributes)
    except ValueError as e:
        _logger.warning("wire_ssmlp_dynamic_seq: %s", e)
        return

    rank = len(ryzenai_onnx_utils.matcher.get_shape(input_ids, extractor))
    start, end = (1, 2) if rank > 1 else (0, 1)

    graph = extractor.graph
    wired: set[int] = set()
    seq_created = False

    for node in list(graph.node):
        if not _is_lm_head(node, graph):
            continue

        ssmlp = _find_ssmlp_before(node, graph)
        if ssmlp is None or not ssmlp.input:
            continue
        if id(ssmlp) in wired or _already_wired(ssmlp):
            continue

        if not seq_created:
            _ensure_seq_node(extractor, graph, pass_id, input_ids, start, end)
            seq_created = True
        _wire(ssmlp)
        wired.add(id(ssmlp))


REPLACEMENT = wire_ssmlp_dynamic_sequence_input
PATTERN: PatternType = []
