# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Fix RoPE-related symbolic dimensions after ``fuse_rope``.

``fuse_rope`` folds RoPE subgraphs into VRope nodes, but their intermediate
symbolic dimensions linger in value_info.  This pass cleans them up so that
downstream partition passes see concrete shapes:

- RoPE area: ``(128*u6*u7*u8)//num_patches`` is always 32 (since
  ``4*u6*u7*u8 == num_patches``), and its 2x variant is 64.
- ``4*u6*u7*u8`` equals ``num_patches`` by definition.
- ``unk__*`` dims from inlined Loop bodies are either dead (not consumed by any
  node) or can be resolved from producer input shapes.

This pass replaces known constant expressions with concrete values, substitutes
num_patches-equivalent expressions, and cleans up dead unk__ value_info entries.
"""

from __future__ import annotations

import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.passes import global_pass

# Symbolic dim expressions that are always a concrete integer.
_CONST_DIMS: dict[str, int] = {
    "((128*u6*u7*u8)//num_patches)": 32,
    "2*(((128*u6*u7*u8)//num_patches))": 64,
    # Position embedding area: 256 * h*w / ((h/2)*(w/2)) = 256*4 = 1024
    "((256*u1*u2)//(u3*u4))": 1024,
}

# Symbolic dim expressions equivalent to ``num_patches``.
# 4*u6*u7*u8 comes from the RoPE area, 4*u0*u3*u4 from position embeddings:
# both equal t * (h/2)*2 * (w/2)*2 = t*h*w = num_patches.
_NP_EQUIV: set[str] = {"4*u6*u7*u8", "4*u0*u3*u4"}

# Symbolic dims that should be renamed to a ``num_patches``-derived expression.
# ``num_logical_patches`` = num_patches // (spatial_merge_size ** 2) = num_patches // 4
_DIM_RENAME: dict[str, str] = {
    "(num_patches//4)": "num_logical_patches",
}


def _get_vi_dims(vi: onnx.ValueInfoProto) -> list[tuple[str, int]]:
    """Return ``[(dim_param, dim_value), ...]`` for each shape dim."""
    result: list[tuple[str, int]] = []
    if vi.type.tensor_type.HasField("shape"):
        for d in vi.type.tensor_type.shape.dim:
            result.append((d.dim_param, d.dim_value))
    return result


@global_pass
def replacement(
    extractor: onnx.utils.Extractor,
    _pass_id: str,
    _subgraph: list[onnx.NodeProto],
    _params: ryzenai_onnx_utils.ReplaceParams,
) -> None:
    """Replace known constant/equivalent symbolic dims and clean up dead unk__ entries."""
    graph = extractor.graph

    # ── Phase 1: Replace known constant / num_patches-equivalent dims ──
    for vi in list(graph.value_info) + list(graph.output):
        if not vi.type.tensor_type.HasField("shape"):
            continue
        for d in vi.type.tensor_type.shape.dim:
            if not d.dim_param:
                continue
            if d.dim_param in _CONST_DIMS:
                val = _CONST_DIMS[d.dim_param]
                d.ClearField("dim_param")
                d.dim_value = val
            elif d.dim_param in _NP_EQUIV:
                d.dim_param = "num_patches"
            elif d.dim_param in _DIM_RENAME:
                d.dim_param = _DIM_RENAME[d.dim_param]

    # Mirror the same changes into extractor.vimap
    for vi in extractor.vimap.values():
        if not vi.type.tensor_type.HasField("shape"):
            continue
        for d in vi.type.tensor_type.shape.dim:
            if not d.dim_param:
                continue
            if d.dim_param in _CONST_DIMS:
                val = _CONST_DIMS[d.dim_param]
                d.ClearField("dim_param")
                d.dim_value = val
            elif d.dim_param in _NP_EQUIV:
                d.dim_param = "num_patches"
            elif d.dim_param in _DIM_RENAME:
                d.dim_param = _DIM_RENAME[d.dim_param]

    # ── Phase 2: Remove dead unk__* value_info entries ──
    live_tensors: set[str] = set()
    for n in graph.node:
        for t in list(n.input) + list(n.output):
            live_tensors.add(t)
    for inp in graph.input:
        live_tensors.add(inp.name)
    for out in graph.output:
        live_tensors.add(out.name)

    dead_unk = []
    remaining_vi = []
    for vi in graph.value_info:
        has_unk = False
        if vi.type.tensor_type.HasField("shape"):
            for d in vi.type.tensor_type.shape.dim:
                if d.dim_param and "unk__" in d.dim_param:
                    has_unk = True
                    break
        if has_unk and vi.name not in live_tensors:
            dead_unk.append(vi.name)
        else:
            remaining_vi.append(vi)

    if dead_unk:
        del graph.value_info[:]
        graph.value_info.extend(remaining_vi)

    # ── Phase 3: Fix remaining live unk__* dims from producer input shapes ──
    shape_map: dict[str, list[tuple[str, int]]] = {}
    for vi in list(graph.value_info) + list(graph.input) + list(graph.output):
        shape_map[vi.name] = _get_vi_dims(vi)

    node_by_output: dict[str, onnx.NodeProto] = {}
    for n in graph.node:
        for o in n.output:
            node_by_output[o] = n

    for vi in graph.value_info:
        if not vi.type.tensor_type.HasField("shape"):
            continue
        dims = vi.type.tensor_type.shape.dim
        has_unk = any(d.dim_param and "unk__" in d.dim_param for d in dims)
        if not has_unk:
            continue

        producer = node_by_output.get(vi.name)
        if producer is None:
            continue

        # Try to infer each unk__ dim from the producer's input shapes.
        # For element-wise ops (Add, Mul, Sub), output shape = broadcast of inputs.
        # For Tile, output dim[i] = input dim[i] * repeats[i].
        if producer.op_type in ("Add", "Mul", "Sub", "Div"):
            # Use the input with the most known (non-unk) dims.
            best_shape: list[tuple[str, int]] | None = None
            for inp in producer.input:
                s = shape_map.get(inp, [])
                if s and (best_shape is None or len(s) >= len(best_shape)):
                    has_known = not any(p and "unk__" in p for p, _ in s)
                    if has_known:
                        best_shape = s
            if best_shape and len(best_shape) == len(list(dims)):
                for i, d in enumerate(dims):
                    if d.dim_param and "unk__" in d.dim_param:
                        ref_param, ref_val = best_shape[i]
                        if ref_param:
                            d.dim_param = ref_param
                        elif ref_val:
                            d.ClearField("dim_param")
                            d.dim_value = ref_val

    # Mirror Phase 3 fixes into extractor.vimap
    for vi in graph.value_info:
        ext_vi = extractor.vimap.get(vi.name)
        if ext_vi is None or ext_vi is vi:
            continue
        if not vi.type.tensor_type.HasField("shape"):
            continue
        src_dims = vi.type.tensor_type.shape.dim
        if not ext_vi.type.tensor_type.HasField("shape"):
            continue
        dst_dims = ext_vi.type.tensor_type.shape.dim
        if len(src_dims) != len(dst_dims):
            continue
        for s, dd in zip(src_dims, dst_dims, strict=True):
            if s.dim_param:
                dd.ClearField("dim_value")
                dd.dim_param = s.dim_param
            elif s.dim_value:
                dd.ClearField("dim_param")
                dd.dim_value = s.dim_value


PATTERN = []
REPLACEMENT = replacement
