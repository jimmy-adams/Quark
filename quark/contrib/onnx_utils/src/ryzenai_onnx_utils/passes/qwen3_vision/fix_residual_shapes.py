# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Insert entry Reshape and update stale 2D value_info after ``gemm_to_matmul``.

After ``gemm_to_matmul`` converts Gemm nodes to 3D MatMul+Add, the residual
chain is effectively 3D, but the first block's input is still 2D (from patch
embedding).  This pass:

1. Inserts an entry Reshape(2D->3D) at the residual chain head so the first
   block's Add sees two 3D inputs (avoiding broadcast ambiguity for ORT).
2. Updates stale 2D value_info for residual Adds and LayerNorms to 3D.
"""

from __future__ import annotations

from collections import defaultdict

import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.matcher import get_dtype, get_shape
from ryzenai_onnx_utils.passes import global_pass
from ryzenai_onnx_utils.transform.reshape import add_reshape


def _get_vi_shape(vi: onnx.ValueInfoProto) -> list[int | str]:
    """Extract shape dimensions from a ValueInfoProto as ints or symbolic strings."""
    shape: list[int | str] = []
    if vi.type.tensor_type.HasField("shape"):
        for d in vi.type.tensor_type.shape.dim:
            if d.dim_param:
                shape.append(d.dim_param)
            elif d.dim_value:
                shape.append(d.dim_value)
            else:
                shape.append(0)
    return shape


def _set_vi_shape(vi: onnx.ValueInfoProto, shape: list[int | str]) -> None:
    """Overwrite the shape dimensions of a ValueInfoProto."""
    vi.type.tensor_type.shape.ClearField("dim")
    for dim_val in shape:
        new_dim = vi.type.tensor_type.shape.dim.add()
        if isinstance(dim_val, str):
            new_dim.dim_param = dim_val
        else:
            new_dim.dim_value = dim_val


@global_pass
def replacement(
    extractor: onnx.utils.Extractor,
    _pass_id: str,
    _subgraph: list[onnx.NodeProto],
    _params: ryzenai_onnx_utils.ReplaceParams,
) -> None:
    """Insert entry Reshape and update stale 2D value_info."""
    graph = extractor.graph
    init_names = {i.name for i in graph.initializer}

    # ── Phase 1: Insert entry Reshape (2D->3D) at the residual chain head ──
    # gemm_to_matmul outputs are 3D. The first block's residual Add has one 3D
    # input (from a Gemm-turned-MatMul+Add) and one 2D input (from the patch
    # embedding). Find that 2D input and insert a Reshape(2D->3D).
    consumers: dict[str, list[onnx.NodeProto]] = defaultdict(list)
    for n in graph.node:
        for inp in n.input:
            consumers[inp].append(n)

    node_by_output: dict[str, onnx.NodeProto] = {}
    for n in graph.node:
        for o in n.output:
            node_by_output[o] = n

    # Identify 3D tensors produced by gemm_to_matmul (Add/Gelu outputs with 3D value_info)
    vimap_all: dict[str, onnx.ValueInfoProto] = {vi.name: vi for vi in graph.value_info}
    vimap_all.update({vi.name: vi for vi in graph.input})

    def _vi_ndim(name: str) -> int:
        vi = vimap_all.get(name) or extractor.vimap.get(name)
        if vi is None:
            return -1
        return len(_get_vi_shape(vi))

    entry_tensor: str | None = None
    entry_shape: list[int | str] | None = None

    for n in graph.node:
        if n.op_type != "Add":
            continue
        if n.input[0] in init_names or n.input[1] in init_names:
            continue
        dims = [_vi_ndim(n.input[0]), _vi_ndim(n.input[1])]
        if sorted(dims) != [2, 3]:
            continue
        # Found a residual Add with one 2D and one 3D input — the 2D one is the entry
        idx_2d = dims.index(2)
        entry_tensor = n.input[idx_2d]
        try:
            entry_shape = list(get_shape(entry_tensor, extractor))
        except (ValueError, KeyError):
            entry_tensor = None
            continue
        if len(entry_shape) == 2:
            break
        entry_tensor = None

    nodes_to_remove: set[int] = set()
    new_nodes: list[onnx.NodeProto] = []
    new_inits: list[onnx.TensorProto] = []

    if entry_tensor and entry_shape:
        # Check if entry tensor comes from a no-op Reshape — collapse it
        old_names: set[str] = {entry_tensor}
        src = node_by_output.get(entry_tensor)
        if src and src.op_type == "Reshape":
            try:
                if get_shape(src.input[0], extractor) == get_shape(src.output[0], extractor):
                    entry_tensor = src.input[0]
                    entry_shape = list(get_shape(entry_tensor, extractor))
                    old_names.add(entry_tensor)
                    nodes_to_remove.add(id(src))
            except (ValueError, KeyError):
                pass

        dtype = get_dtype(entry_tensor, extractor)
        entry_3d = f"{entry_tensor}_lift3d"
        reshape_node, tvis_entry, shape_init = add_reshape(
            entry_tensor,
            f"{entry_tensor}_lift3d_shape",
            entry_3d,
            dtype,
            in_shape=entry_shape,
            out_shape=[1] + entry_shape,
            name="Reshape_lift3d_entry",
        )
        new_nodes.append(reshape_node)
        new_inits.append(shape_init)
        for tvi in tvis_entry:
            graph.value_info.append(tvi)
            extractor.vimap[tvi.name] = tvi

        # Rewire all consumers of the old 2D tensor(s) to use the new 3D output
        for n in graph.node:
            if id(n) in nodes_to_remove:
                continue
            for idx, inp in enumerate(n.input):
                if inp in old_names:
                    n.input[idx] = entry_3d

    if nodes_to_remove or new_nodes:
        remaining = [n for n in graph.node if id(n) not in nodes_to_remove]
        del graph.node[:]
        graph.node.extend(new_nodes + remaining)
        for init in new_inits:
            graph.initializer.append(init)
            extractor.wmap[init.name] = init

    # ── Phase 2: Fix stale 2D value_info for residual Adds and LayerNorms ──
    vimap: dict[str, onnx.ValueInfoProto] = {vi.name: vi for vi in graph.value_info}

    def _update_2d_to_3d(name: str) -> None:
        for m in (vimap, extractor.vimap):
            vi = m.get(name)
            if vi is None:
                continue
            s = _get_vi_shape(vi)
            if len(s) == 2:
                _set_vi_shape(vi, [1] + s)

    for n in graph.node:
        if n.op_type == "Add" and n.input[0] not in init_names and n.input[1] not in init_names:
            _update_2d_to_3d(n.output[0])
        elif n.op_type == "LayerNormalization":
            for o in n.output:
                if o:
                    _update_2d_to_3d(o)


PATTERN = []
REPLACEMENT = replacement
