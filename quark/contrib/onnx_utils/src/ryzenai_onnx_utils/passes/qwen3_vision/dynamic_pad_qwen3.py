# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Dynamic padding pass for Qwen3-VL vision encoder.

Three phases run as a single graph pass:

  Phase 1  Insert ``com.ryzenai::DynamicPad`` on every graph input whose shape
  contains ``num_patches`` (e.g. ``pixel_values``).  All downstream consumers
  are rewired to the padded tensor.

  Phase 2  Call ``find_cross_branch_roots`` to locate the minimal set of
  grid-branch tensors (from ``image_grid_thw``) that feed nodes also consuming
  pixel data.  One DynamicPad per root; rewiring only the root's direct
  transparent-op or cross-branch consumers propagates padding naturally
  downstream.

  Phase 3  Crop each graph output back to the actual (unpadded) patch count.
  ``make_shape_gather_nodes`` extracts ``pixel_values.shape[0]`` at runtime;
  ``make_arith_node`` divides by the spatial merge factor (4 for Qwen3-VL 2×2
  merge) to get ``num_logical_patches``; ``make_slice_nodes`` inserts a single
  ``Slice`` on axis 0.  The graph output TypeProto patch dim is cleared to
  ``"dynamic_sliced"`` so ORT's SymbolicShapeInference cannot re-stamp a
  concrete padded value and cause a pre-allocation mismatch at runtime.

YAML attributes
---------------
dynamic_shape_graph  bool  master enable
dynamic_shape_list   list  [{num_patches: 576, num_logical_patches: 144}, ...]
"""

from __future__ import annotations

import onnx

import ryzenai_onnx_utils
import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.matcher import (
    get_dtype,
    get_shape,
    get_shapes,
    replace_tvis,
)
from ryzenai_onnx_utils.passes import global_pass
from ryzenai_onnx_utils.passes.sd3.dynamic_pad_mmdit import (
    make_arith_node,
    make_dynamic_pad_node,
    make_shape_gather_nodes,
)

_NUM_PATCHES = "num_patches"

# Cast ops whose output dtype DynamicPad does not support (e.g. bfloat16).
# find_root traces backwards through these so the DynamicPad is inserted on
# the pre-cast (supported) tensor; the cast then produces a padded output of
# the target dtype without DynamicPad ever seeing the unsupported dtype.
_TRANSPARENT_OPS = frozenset({"Cast", "CastAvx"})


def find_cross_branch_roots(
    graph: onnx.GraphProto,
    pixel_seeds: list[str],
    grid_seeds: list[str],
    inits: set[str],
    transparent_ops: frozenset[str] = _TRANSPARENT_OPS,
) -> dict[str, list[tuple[onnx.NodeProto, int]]]:
    """Find grid-branch tensors that must be padded to satisfy cross-branch nodes.

    A cross-branch node consumes inputs from both the pixel branch (reachable
    from *pixel_seeds*) and the grid branch (reachable from *grid_seeds*).
    For each such grid input, *find_root* traces backwards through
    *transparent_ops* (Cast/CastAvx) to the pre-cast tensor so that:

    * DynamicPad is inserted on a supported dtype (e.g. float32, not bfloat16).
    * One padded tensor serves all downstream transparent consumers naturally.

    Returns a dict mapping each unique root to the ``(node, input_index)``
    pairs that must be rewired to the padded output.  Only transparent-op and
    cross-branch consumers are rewired; grid-only non-transparent consumers are
    left untouched and appear as independent roots if they also need padding.
    """
    cmap: dict[str, list[onnx.NodeProto]] = {}
    pmap: dict[str, onnx.NodeProto] = {}
    for node in graph.node:
        for out in node.output:
            if out:
                pmap[out] = node
        for inp in node.input:
            if inp:
                cmap.setdefault(inp, []).append(node)

    def bfs(seeds: list[str]) -> set[str]:
        visited: set[str] = set()
        stack = list(seeds)
        while stack:
            t = stack.pop()
            if t in visited:
                continue
            visited.add(t)
            for node in cmap.get(t, []):
                for o in node.output:
                    if o:
                        stack.append(o)
        return visited

    pixel_reach = bfs(pixel_seeds)
    grid_reach = bfs(grid_seeds)

    def is_grid_candidate(t: str) -> bool:
        return t in grid_reach and t not in pixel_reach and t not in inits

    def find_root(t: str) -> str:
        """Walk back through transparent ops to the earliest safe pad point."""
        while t in pmap:
            node = pmap[t]
            if node.op_type not in transparent_ops:
                break
            pred = next((inp for inp in node.input if is_grid_candidate(inp)), None)
            if pred is None:
                break
            t = pred
        return t

    def is_cross_branch(node: onnx.NodeProto) -> bool:
        return any(inp in pixel_reach for inp in node.input if inp)

    roots: set[str] = set()
    for node in graph.node:
        if not is_cross_branch(node):
            continue
        for inp in node.input:
            if is_grid_candidate(inp):
                roots.add(find_root(inp))

    return {
        root: [
            (node, i)
            for node in cmap.get(root, [])
            for i, inp in enumerate(node.input)
            if inp == root and (node.op_type in transparent_ops or is_cross_branch(node))
        ]
        for root in roots
    }


def _insert_dynamic_pads(
    extractor: onnx.utils.Extractor,
    new_nodes: list[onnx.NodeProto],
    new_tvis: list[onnx.ValueInfoProto],
) -> bool:
    """Insert DynamicPad on pixel inputs and grid roots feeding cross-branch nodes."""
    graph = extractor.graph
    inits = {x.name for x in graph.initializer}

    def make_pad(name: str) -> str:
        """Insert a DynamicPad for *name*, return the padded output name."""
        try:
            dtype = get_dtype(name, extractor)
        except (ValueError, KeyError):
            dtype = next(
                (vi.type.tensor_type.elem_type for vi in graph.value_info if vi.name == name),
                onnx.TensorProto.FLOAT,
            )
        try:
            shape: object = get_shape(name, extractor)
        except (ValueError, KeyError):
            vi = next((v for v in graph.value_info if v.name == name), None)
            shape = (
                tuple(d.dim_param if d.dim_param else (d.dim_value or None) for d in vi.type.tensor_type.shape.dim)
                if vi and vi.type.tensor_type.HasField("shape")
                else None
            )
        pad_node, pad_tvi, padded = make_dynamic_pad_node(name, extractor, input_shape=shape, dtype=dtype)
        new_nodes.append(pad_node)
        new_tvis.append(pad_tvi)
        return padded

    # --- Phase 1: pad graph inputs that carry num_patches, rewire all consumers ---
    pixel_padded: list[str] = []
    grid_inputs: list[str] = []
    for inp in graph.input:
        if inp.name in inits:
            continue
        try:
            shape = get_shapes([inp.name], extractor)[0]
        except (ValueError, KeyError):
            continue
        if _NUM_PATCHES in shape:
            padded = make_pad(inp.name)
            for node in graph.node:
                for i, x in enumerate(node.input):
                    if x == inp.name:
                        node.input[i] = padded
            pixel_padded.append(padded)
        else:
            grid_inputs.append(inp.name)

    if not pixel_padded:
        return False

    # --- Phase 2: pad grid roots that feed cross-branch nodes ---
    # pixel_values consumers were all rewired in Phase 1, so seed from the
    # padded outputs only (original graph input name has no cmap edges).
    pixel_seeds = pixel_padded + [
        o for n in graph.node if n.op_type == "DynamicPad" and (n.domain or "") == "com.ryzenai" for o in n.output
    ]

    cross_roots = find_cross_branch_roots(graph, pixel_seeds, grid_inputs, inits)
    for root, consumers in cross_roots.items():
        padded = make_pad(root)
        for node, idx in consumers:
            node.input[idx] = padded

    return True


@global_pass
def replacement(
    extractor: onnx.utils.Extractor,
    _pass_id: str,
    _subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> None:
    """Insert DynamicPad on pixel/grid inputs and crop outputs to actual patch count."""
    if not params.attributes.get("dynamic_shape_graph", False):
        return

    # --- Phases 1 & 2: insert DynamicPad nodes ---
    pad_nodes: list[onnx.NodeProto] = []
    pad_tvis: list[onnx.ValueInfoProto] = []
    did_pad = _insert_dynamic_pads(extractor, pad_nodes, pad_tvis)
    if did_pad:
        extractor.model.graph.node.extend(pad_nodes)
        replace_tvis(pad_tvis, extractor)

    # --- Phase 3: crop outputs to actual patch count ---
    graph = extractor.graph
    input_names = [x.name for x in graph.input]
    output_names = [x.name for x in graph.output]
    new_nodes = []
    new_tvis = []
    initializers = []

    # Find the first graph input that carries num_patches on axis 0.
    dyn_input_names = [
        n for n, s in zip(input_names, get_shapes(input_names, extractor), strict=False) if _NUM_PATCHES in s
    ]
    gather_nodes, gather_inits, gather_tvis, gather_outputs = make_shape_gather_nodes(
        dyn_input_names[0], [("num_patches", 0)]
    )
    new_nodes.extend(gather_nodes)
    new_tvis.extend(gather_tvis)
    initializers.extend(gather_inits)

    # Qwen3-VL uses 2×2 spatial merge → divide num_patches by 4 to get
    # num_logical_patches.  Shape(pixel_values)[0] gives the actual (unpadded)
    # count, so at runtime ends = actual_patches / 4 = actual_logical_patches.
    arith_node, arith_init, arith_tvi, ends_name = make_arith_node(gather_outputs["num_patches"], "Div", 4)
    new_nodes.append(arith_node)
    initializers.append(arith_init)
    new_tvis.append(arith_tvi)

    for output_name in output_names:
        dtype = get_dtype(output_name, extractor)
        internal_name = f"{output_name}_padded"

        # Rename the current producer of output_name so we can insert our Slice.
        for node in graph.node:
            for idx, out in enumerate(node.output):
                if out == output_name:
                    node.output[idx] = internal_name

        slice_nodes, slice_inits, slice_tvis, _ = ryzenai_onnx_utils.matcher.make_slice_nodes(
            input_tensor_name=internal_name,
            dims=[("num_patches", 0, 0)],
            slice_ends={"num_patches": ends_name},
            dtype=dtype,
        )
        slice_nodes[-1].output[0] = output_name
        new_nodes.extend(slice_nodes)
        initializers.extend(slice_inits)
        new_tvis.extend(slice_tvis)
        new_tvis.append(onnx.helper.make_tensor_value_info(internal_name, dtype, None))

        # Clear the graph output patch dim so ORT's SymbolicShapeInference cannot
        # stamp a concrete padded value (e.g. 144) and cause a pre-allocation
        # mismatch when the runtime kernel yields the actual count (e.g. 54).
        go = next((x for x in graph.output if x.name == output_name), None)
        if go is not None and go.type.tensor_type.HasField("shape"):
            d = go.type.tensor_type.shape.dim[0]
            d.ClearField("dim_value")
            d.dim_param = "dynamic_sliced"

    for init in initializers:
        extractor.wmap[init.name] = init
    extractor.model.graph.node.extend(new_nodes)
    replace_tvis(new_tvis, extractor)


PATTERN = []
REPLACEMENT = replacement
