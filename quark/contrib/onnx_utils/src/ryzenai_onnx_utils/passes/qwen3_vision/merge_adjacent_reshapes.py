# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Merge adjacent Reshape chains.

After ``gemm_to_matmul`` and ``fix_residual_shapes`` the graph may contain
redundant adjacent Reshape pairs — either no-op pairs (same input/output shape)
or chains that can be collapsed into a single Reshape.  This pass removes or
merges them, iterating to handle longer chains.
"""

from __future__ import annotations

from collections import defaultdict

import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.matcher import get_dtype, get_shape, replace_tvis
from ryzenai_onnx_utils.passes import global_pass
from ryzenai_onnx_utils.transform.reshape import add_reshape


@global_pass
def replacement(
    extractor: onnx.utils.Extractor,
    _pass_id: str,
    _subgraph: list[onnx.NodeProto],
    _params: ryzenai_onnx_utils.ReplaceParams,
) -> None:
    """Merge adjacent Reshape chains."""
    graph = extractor.graph

    # 1: No-op Reshapes after LayerNorm (LN output shape == Reshape output shape)
    producer_map: dict[str, onnx.NodeProto] = {}
    for n in graph.node:
        for o in n.output:
            producer_map[o] = n
    consumers: dict[str, list[onnx.NodeProto]] = defaultdict(list)
    for n in graph.node:
        for inp in n.input:
            consumers[inp].append(n)

    ln_remove: set[int] = set()
    for n in graph.node:
        if n.op_type != "Reshape":
            continue
        prod = producer_map.get(n.input[0])
        if not prod or prod.op_type != "LayerNormalization":
            continue
        try:
            if get_shape(n.input[0], extractor) == get_shape(n.output[0], extractor):
                for c in consumers.get(n.output[0], []):
                    for idx, inp in enumerate(c.input):
                        if inp == n.output[0]:
                            c.input[idx] = n.input[0]
                ln_remove.add(id(n))
        except (ValueError, KeyError):
            continue

    if ln_remove:
        remaining = [n for n in graph.node if id(n) not in ln_remove]
        del graph.node[:]
        graph.node.extend(remaining)

    # 2: Generic 2-Reshape chains (iterate for longer chains)
    for _iteration in range(3):
        consumers2: dict[str, list[onnx.NodeProto]] = defaultdict(list)
        for n in graph.node:
            for inp in n.input:
                consumers2[inp].append(n)

        merge_remove: set[int] = set()
        merge_new_nodes: list[onnx.NodeProto] = []
        merge_new_inits: list[onnx.TensorProto] = []
        merge_new_tvis: list[onnx.ValueInfoProto] = []

        for n in graph.node:
            if n.op_type != "Reshape" or id(n) in merge_remove:
                continue
            out_consumers = consumers2.get(n.output[0], [])
            if len(out_consumers) != 1 or out_consumers[0].op_type != "Reshape":
                continue
            r2 = out_consumers[0]
            if id(r2) in merge_remove:
                continue

            try:
                in_shape = get_shape(n.input[0], extractor)
                out_shape = get_shape(r2.output[0], extractor)
            except (ValueError, KeyError):
                continue

            if in_shape == out_shape:
                for c in consumers2.get(r2.output[0], []):
                    for idx, inp in enumerate(c.input):
                        if inp == r2.output[0]:
                            c.input[idx] = n.input[0]
                for graph_out in graph.output:
                    if graph_out.name == r2.output[0]:
                        graph_out.name = n.input[0]
                merge_remove.add(id(n))
                merge_remove.add(id(r2))
            else:
                num_dynamic = 0
                for i, d in enumerate(out_shape):
                    if isinstance(d, str):
                        if i < len(in_shape) and in_shape[i] == d:
                            continue
                        num_dynamic += 1
                if num_dynamic > 1:
                    continue

                in_suffix = n.input[0].replace("/", "_").replace(".", "_")
                out_suffix = r2.output[0].replace("/", "_").replace(".", "_")
                shape_name = f"shape_merged_{_iteration}_{in_suffix}_{out_suffix}"
                node_name = f"Reshape_merged_{_iteration}_{out_suffix}"
                try:
                    new_r, r_tvis, shape_tensor = add_reshape(
                        n.input[0],
                        shape_name,
                        r2.output[0],
                        get_dtype(n.input[0], extractor),
                        in_shape,
                        out_shape,
                        name=node_name,
                    )
                except ValueError:
                    continue

                merge_new_nodes.append(new_r)
                merge_new_inits.append(shape_tensor)
                merge_new_tvis.append(r_tvis[2])
                merge_remove.add(id(n))
                merge_remove.add(id(r2))

        if not merge_remove:
            break

        remaining = [n for n in graph.node if id(n) not in merge_remove]
        del graph.node[:]
        graph.node.extend(remaining + merge_new_nodes)

        for init in merge_new_inits:
            graph.initializer.append(init)
            extractor.wmap[init.name] = init
        if merge_new_tvis:
            replace_tvis(merge_new_tvis, extractor)


PATTERN = []
REPLACEMENT = replacement
