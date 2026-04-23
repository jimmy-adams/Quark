# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
Rename intermediate dim_params that collide with global I/O symbolic dimensions
but have no data-flow connection to the I/O tensor that declares them.

After ORT symbolic shape inference, intermediate value_info entries can carry
a dim_param string (e.g. "batch_size") that matches a global I/O dim. When a
node's output carries such a dim but none of the node's inputs do, the annotation
is spurious — the dimension was not propagated from any input that declares it.

This pass detects such annotations and renames them to
``__local_{original}_{counter}`` so they no longer collide with global dims.

Some ops are exempt because their output shape on some axis is determined by the
VALUES of an input tensor rather than the SHAPES of input tensors, so the output
can legitimately carry a global dim that isn't in any input's shape dims.
"""

import logging

import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.passes import global_pass
from ryzenai_onnx_utils.typing import PatternType

_logger = logging.getLogger(__name__)

# Ops whose output shape on some axis is determined by the VALUES of an input
# tensor (not the shapes of input tensors). Their output can legitimately carry
# a global dim_param that isn't present on any input's shape.
#
#   Slice           sliced-axis size = f(starts, ends, steps values)
#   Pad             padded-axis size = data-axis size + pads values
#   Tile            output dims = data dims × repeats values
#   Expand          output shape from the `shape` input's values (broadcast with data)
#   Range           entire output size from start/limit/delta values
#   ConstantOfShape all output dims from `shape` input values
#   TopK            k-axis size from the `k` input value
_SHAPE_FROM_VALUES_OPS = frozenset(
    {
        "Slice",
        "Pad",
        "Tile",
        "Expand",
        "Range",
        "ConstantOfShape",
        "TopK",
    }
)


def _collect_dims(tvi: onnx.ValueInfoProto) -> set[str]:
    """Return the set of non-empty dim_param strings in a tensor's shape."""
    dims: set[str] = set()
    if not tvi.type.HasField("tensor_type"):
        return dims
    tt = tvi.type.tensor_type
    if not tt.HasField("shape"):
        return dims
    for dim in tt.shape.dim:
        if dim.HasField("dim_param") and dim.dim_param:
            dims.add(dim.dim_param)
    return dims


def custom_overrides(node: onnx.NodeProto, extractor: onnx.utils.Extractor) -> bool:
    """
    Some models require special handling for certain ops to skip renaming their
    output dimensions even if they'd otherwise be.

    Args:
        node (onnx.NodeProto): Node to check
        extractor (onnx.utils.Extractor): Extractor

    Returns:
        bool: False if the node should be skipped
    """

    # LFM2-1.2B has reshape nodes where the input shape is wrongly labeled as
    # one-dimensional. The output shape is correctly three-dimensional:
    # [batch_size, seq_len, hidden_dim] which get inferred as spurious
    if node.op_type == "Reshape":
        input_shape = ryzenai_onnx_utils.matcher.get_shape(node.input[0], extractor)
        output_shape = ryzenai_onnx_utils.matcher.get_shape(node.output[0], extractor)
        if len(input_shape) == 1 and len(output_shape) == 3:
            return False

    return True


@global_pass
def rename_local_dims(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> None:
    graph = extractor.graph

    # Step 1: collect all symbolic dims declared on graph inputs.
    global_input_dims: set[str] = set()
    for tvi in graph.input:
        global_input_dims.update(_collect_dims(tvi))

    if not global_input_dims:
        return

    # Step 2: build a map from value name → set of symbolic dims in its shape.
    # Covers graph inputs and all intermediate values.
    value_dims: dict[str, set[str]] = {}
    for tvi in graph.input:
        value_dims[tvi.name] = _collect_dims(tvi)
    for vi in graph.value_info:
        value_dims[vi.name] = _collect_dims(vi)

    # Map output name → value_info so we can mutate dim_params in place.
    vi_map: dict[str, onnx.ValueInfoProto] = {vi.name: vi for vi in graph.value_info}

    # Step 3: for each node, rename output dims that are in global_input_dims
    # but absent from all of the node's inputs (i.e. not propagated from them).
    # _SHAPE_FROM_VALUES_OPS are exempt: their output shape can legitimately
    # carry a global dim derived from input values rather than input shapes.
    counter = 0
    for node in graph.node:
        if node.op_type in _SHAPE_FROM_VALUES_OPS:
            continue

        if not custom_overrides(node, extractor):
            continue

        input_dims: set[str] = set()
        for inp in node.input:
            if inp:
                input_dims.update(value_dims.get(inp, set()))

        for out in node.output:
            if not out or out not in vi_map:
                continue
            vi = vi_map[out]
            tt = vi.type.tensor_type
            for dim in tt.shape.dim:
                if not dim.HasField("dim_param") or not dim.dim_param:
                    continue
                original = dim.dim_param
                if original not in global_input_dims:
                    continue
                if original in input_dims:
                    continue
                # Spurious: this global dim was not carried by any input.
                new_name = f"__local_{original}_{counter}"
                _logger.debug(
                    "Renaming spurious dim_param %r on value %r to %r",
                    original,
                    out,
                    new_name,
                )
                dim.dim_param = new_name
                counter += 1


PATTERN: PatternType = []
REPLACEMENT = rename_local_dims
