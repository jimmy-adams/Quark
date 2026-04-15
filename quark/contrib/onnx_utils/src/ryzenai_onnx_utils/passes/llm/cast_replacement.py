# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Helpers for building BF16-wrapped replacement nodes in eager passes.

``make_bf16_cast_wrapped_node`` centralises the repeated boilerplate that every
eager-replacement pass uses to:

  1. Insert FP16→BF16 pre-cast nodes before selected inputs.
  2. Insert BF16→FP16 post-cast nodes after selected outputs.
  3. Construct the new custom-domain node wired to those cast intermediates.

The suffix functions and predicates (``eager_hybrid_precast_suffix`` etc.) let
downstream passes identify cast nodes that were inserted by this module,
for example to fold them into compute kernels.

All cast indices are resolved from ``op_indices`` so that individual passes do
not need to hard-code them.
"""

from __future__ import annotations

import onnx
import onnx.helper

import ryzenai_onnx_utils.matcher
import ryzenai_onnx_utils.transform.cast as cast
from ryzenai_onnx_utils.passes.llm.op_indices import INPUT_INDICES_BF16_CASTS, OUTPUT_INDICES_BF16_CASTS


def make_bf16_cast_wrapped_node(
    node: onnx.NodeProto,
    new_op_type: str,
    pass_id: str,
    domain: str,
    extractor: onnx.utils.Extractor,
    eager_hybrid: bool = True,
    input_select: list[int] | None = None,
    output_select: list[int] | None = None,
) -> tuple[onnx.NodeProto, list[onnx.NodeProto], list[onnx.ValueInfoProto]]:
    """Build a new node with FP16↔BF16 casts wrapping its boundary inputs/outputs.

    For each input index listed in ``INPUT_INDICES_BF16_CASTS`` a FP16→BF16 ``CastAvx``
    node is inserted.  For each output index listed in ``OUTPUT_INDICES_BF16_CASTS``
    (that is in-bounds) a BF16→FP16 ``CastAvx`` node is inserted. The new node
    is then wired to the intermediate wire names produced/consumed by those cast nodes.

    Parameters
    ----------
    node:
        The original ONNX node being replaced.
    new_op_type:
        ``op_type`` for the replacement node (e.g. ``"MatMulNBits"``).
    pass_id:
        Unique pass identifier string used to derive intermediate wire names.
    domain:
        ONNX domain for the replacement node (e.g. ``"com.ryzenai"``).
    extractor:
        Model extractor used by the cast utilities for shape/dtype look-up.
    eager_hybrid:
        When ``True`` (default) appends a hybrid cast suffix to pre-cast node
        names and a hybrid cast suffix to post-cast node names.  The
        ``hybrid_llm_add_cast_attributes`` cleanup pass relies on these
        suffixes to locate and remove the cast nodes.
    input_select:
        When ``None`` (default) all inputs of ``node`` are forwarded to the
        new node (with cast positions replaced by wire names).  When a list
        is supplied only those original input indices are included, in order.
    output_select:
        When ``None`` (default) all outputs of ``node`` are forwarded to the
        new node (with cast positions replaced by wire names).  When a list
        is supplied only those original output indices are included, in order.

    Returns
    -------
    new_node:
        The constructed replacement node (not included in ``cast_nodes``).
    cast_nodes:
        All pre- and post-cast nodes in insertion order.
    tvis:
        All ``ValueInfoProto`` objects emitted by the cast utilities
        (needed by the caller to call ``replace_tvis``).
    """
    cast_in_idxs = INPUT_INDICES_BF16_CASTS.get(node.op_type, [])
    cast_out_idxs = OUTPUT_INDICES_BF16_CASTS.get(node.op_type, [])

    cast_nodes, tvis, pre_cast_wire, post_cast_wire = cast.add_casts_to_from_bf16(
        node, cast_in_idxs, cast_out_idxs, pass_id, domain, extractor, eager_hybrid
    )

    # Build the input list for the new node.
    source_indices = range(len(node.input)) if input_select is None else input_select

    new_inputs: list[str] = []
    for idx in source_indices:
        if idx >= len(node.input):
            # Guard against caller-supplied input_select values that exceed the
            # actual input count — mirrors the bounds check in the cast loop above.
            continue
        original_name = node.input[idx]
        if idx in cast_in_idxs and original_name in pre_cast_wire:
            new_inputs.append(pre_cast_wire[original_name])
        else:
            new_inputs.append(original_name)

    # Build the output list for the new node, replacing cast positions with
    # the intermediate wire names so that post-cast nodes consume them.
    source_indices = range(len(node.output)) if output_select is None else output_select
    new_outputs: list[str] = []
    for idx in source_indices:
        if idx >= len(node.output):
            # Guard against caller-supplied output_select values that exceed the
            # actual output count — mirrors the bounds check in the cast loop above.
            continue
        original_name = node.output[idx]
        if idx in post_cast_wire:
            new_outputs.append(post_cast_wire[idx])
        else:
            new_outputs.append(original_name)

    new_node = onnx.helper.make_node(
        new_op_type,
        inputs=new_inputs,
        outputs=new_outputs,
        name=node.name + f"_{pass_id}",
        domain=domain,
    )
    ryzenai_onnx_utils.matcher.copy_attributes(node, new_node)

    return new_node, cast_nodes, tvis
