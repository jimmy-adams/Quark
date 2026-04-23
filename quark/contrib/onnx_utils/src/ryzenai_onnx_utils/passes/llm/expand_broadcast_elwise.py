# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
Pre-processing pass that inserts ONNX Expand nodes to materialise one-sided
broadcasts before element-wise binary ops.

The DD ELWMUL and MLADFADD kernels require exact shape matches on both inputs.
When a Mul or Add node has inputs of the same rank but where one has a concrete
``1`` in a position where the other has a non-``1`` value (e.g. ``[B, S, H]``
x ``[B, S, 1]``), this pass inserts:

    Expand(input_to_expand, shape_constant)

where ``shape_constant`` is a static int64 initializer.  The constant uses the
concrete target dimension at each expansion position and ``1`` everywhere else.
Because ``broadcast(X, 1) = X`` for any ``X``, the non-expansion dims are left
unchanged at runtime regardless of their actual (possibly dynamic) value.

Expand nodes are deduplicated: when the same ``(input_to_expand, shape_source)``
pair appears in multiple nodes, exactly one Expand is inserted and reused.

Out of scope (left unchanged):
- Rank mismatches.
- Two-way broadcasting (both inputs have ``1``s in different concrete positions).
- Cases where the shape source has a concrete ``1`` in a position where the
  input to expand has a symbolic dim.
"""

import numpy as np
import onnx
import onnx.helper
import onnx.numpy_helper

import ryzenai_onnx_utils
import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.matcher import replace_tvis
from ryzenai_onnx_utils.passes import global_pass
from ryzenai_onnx_utils.typing import PatternType
from ryzenai_onnx_utils.utils import is_broadcastable


def _find_expand_index(
    shape_a: list[int | str],
    shape_b: list[int | str],
) -> int | None:
    """
    Return the index (0 or 1) of the input that needs expanding, or ``None``.

    An input needs expanding when it has a concrete integer ``1`` in a position
    where the other input has a concrete integer greater than ``1``. Symbolic
    (string) dimensions are skipped in this check.

    Returns ``None`` when:
    - Both inputs have ``1``s in different concrete positions (two-way broadcast).
    - The shape source has a concrete ``1`` where the input to expand has a
      symbolic dim.  ``_build_shape_constant`` would write ``1`` in that slot
      and ONNX broadcast semantics (broadcast(X, 1) = X) would preserve the
      symbolic value correctly — but we conservatively reject this case because
      we cannot statically verify the symbolic dim is not also ``1`` (which
      would make the expansion ambiguous).
    - Neither input has a mismatched ``1``.
    """
    a_needs_expand = any(
        isinstance(da, int) and isinstance(db, int) and da == 1 and db != 1
        for da, db in zip(shape_a, shape_b, strict=True)
    )
    b_needs_expand = any(
        isinstance(da, int) and isinstance(db, int) and db == 1 and da != 1
        for da, db in zip(shape_a, shape_b, strict=True)
    )

    if a_needs_expand and not b_needs_expand:
        # shape_source is b. Conservatively reject when b has a concrete 1 where
        # a has a symbolic dim — we can't verify the symbolic dim is != 1.
        b_has_one_at_symbolic_a = any(
            isinstance(db, int) and db == 1 and isinstance(da, str) for da, db in zip(shape_a, shape_b, strict=True)
        )
        if not b_has_one_at_symbolic_a:
            return 0

    if b_needs_expand and not a_needs_expand:
        # shape_source is a. Same guard for the other direction.
        a_has_one_at_symbolic_b = any(
            isinstance(da, int) and da == 1 and isinstance(db, str) for da, db in zip(shape_a, shape_b, strict=True)
        )
        if not a_has_one_at_symbolic_b:
            return 1

    return None


def _build_shape_constant(
    input_shape: list[int | str],
    target_shape: list[int | str],
) -> list[int]:
    """
    Build the int64 shape constant for an Expand node.

    For each dimension:
    - Use ``target_shape[i]`` where ``input_shape[i]`` is a concrete ``1`` and
      ``target_shape[i]`` is a concrete non-``1`` (the actual expansion dims).
    - Use ``1`` everywhere else — ``broadcast(X, 1) = X`` leaves those dims
      unchanged at runtime regardless of their symbolic or concrete value.

    The result is always a list of plain Python ints, so it can be stored as a
    static initializer without any runtime Shape nodes.
    """
    return [
        d_t if (isinstance(d_i, int) and d_i == 1 and isinstance(d_t, int) and d_t != 1) else 1
        for d_i, d_t in zip(input_shape, target_shape, strict=True)
    ]


@global_pass
def expand_broadcast_elwise(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> None:
    """Insert Expand nodes with static shape constants to materialise one-sided broadcasts."""
    graph = extractor.graph
    # (input_to_expand_name, const_shape_tuple) → expand_output_name.
    # Deduplicates Expand nodes: same narrow input + same target shape → one Expand.
    expand_cache: dict[tuple[str, tuple[int, ...]], str] = {}
    counter = 0

    # Snapshot graph.node so appends during iteration don't revisit new nodes.
    for node in list(graph.node):
        if node.op_type not in {"Mul", "Add"}:
            continue
        if len(node.input) != 2:
            continue

        try:
            shape_a = ryzenai_onnx_utils.matcher.get_shape(node.input[0], extractor)
            shape_b = ryzenai_onnx_utils.matcher.get_shape(node.input[1], extractor)
        except ValueError:
            # Shape not tracked in extractor — skip this node.
            continue
        if len(shape_a) != len(shape_b):
            continue
        if list(shape_a) == list(shape_b):
            continue
        if not is_broadcastable(shape_a, shape_b):
            continue

        expand_idx = _find_expand_index(shape_a, shape_b)
        if expand_idx is None:
            continue

        input_to_expand = node.input[expand_idx]
        input_shape = list(shape_a if expand_idx == 0 else shape_b)
        target_shape = list(shape_b if expand_idx == 0 else shape_a)

        # Static shape constant: concrete target dims at expansion positions,
        # 1 everywhere else (broadcast-neutral).
        const_shape = _build_shape_constant(input_shape, target_shape)

        # Key on the actual constant values, not the source tensor name —
        # two different wide tensors with the same shape share one Expand.
        key = (input_to_expand, tuple(const_shape))
        if key not in expand_cache:
            try:
                input_dtype = ryzenai_onnx_utils.matcher.get_dtype(input_to_expand, extractor)
            except ValueError:
                # Dtype not tracked in extractor — skip this node.
                continue

            shape_const_name = f"expand_shape_{pass_id}_{counter}"
            counter += 1
            init = onnx.numpy_helper.from_array(np.array(const_shape, dtype=np.int64), name=shape_const_name)
            extractor.wmap[init.name] = init
            replace_tvis(
                [onnx.helper.make_tensor_value_info(shape_const_name, onnx.TensorProto.INT64, [len(const_shape)])],
                extractor,
            )

            expand_out_name = f"{input_to_expand}_expanded_{pass_id}_{counter}"
            counter += 1
            expand_node = onnx.helper.make_node(
                "Expand",
                inputs=[input_to_expand, shape_const_name],
                outputs=[expand_out_name],
                name=f"expand_{pass_id}_{counter}",
            )
            graph.node.append(expand_node)
            replace_tvis(
                [onnx.helper.make_tensor_value_info(expand_out_name, input_dtype, target_shape)],
                extractor,
            )
            expand_cache[key] = expand_out_name

        node.input[expand_idx] = expand_cache[key]


PATTERN: PatternType = []
REPLACEMENT = expand_broadcast_elwise
