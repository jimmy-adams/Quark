# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Remove Transpose->Unsqueeze->Reshape chain before SDMHA pre-casts.

After ``mha_to_sd_mha`` replaces MHA with SDMHA, each Q/K/V input
still passes through a Transpose([1,0,2])->Unsqueeze->Reshape->CastAvx
chain (inserted by ``fuse_rope``/``combine_rope``).  This pass removes
that chain so the pre-cast reads directly from the
``[num_heads, seq, head_dim]`` source tensor.

For the V input, if the source tensor is produced by a separate V
linear (MatMul->Add->Reshape->Transpose), the pass additionally
creates an SDGemm node with ``trans_head=1`` that folds the linear
and head-transpose into a single kernel.

72 matches expected (24 layers x 3 inputs Q/K/V).
"""

from __future__ import annotations

import logging
from collections import defaultdict

import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.matcher import (
    add_attribute,
    get_dtype,
    get_shape,
    is_initializer,
)
from ryzenai_onnx_utils.transform.cast import (
    add_cast_bfloat16_to_dtype,
    add_cast_dtype_to_bfloat16,
)
from ryzenai_onnx_utils.typing import PassOutputArgs

_logger = logging.getLogger(__name__)

_NUM_HEADS = 16
_HEAD_DIM = 64


def _try_walk_back_v_gemm(
    v_source: str,
    extractor: onnx.utils.Extractor,
) -> tuple[str, str, str, list[int], list[int], list[onnx.NodeProto]] | None:
    """Try to walk V source back through Transpose1<-Reshape<-Add<-MatMul.

    Returns ``(v_activation, v_weight, v_bias, input_shape, weight_shape, chain_nodes)``
    or *None* if the chain does not match.  *chain_nodes* are the nodes
    to remove (MatMul, Add, Reshape, Transpose1).
    """
    graph = extractor.graph

    producer: dict[str, onnx.NodeProto] = {}
    consumers: dict[str, list[onnx.NodeProto]] = defaultdict(list)
    for n in graph.node:
        for o in n.output:
            producer[o] = n
        for i in n.input:
            consumers[i].append(n)

    transpose1 = producer.get(v_source)
    if transpose1 is None or transpose1.op_type != "Transpose":
        return None

    reshape_3d = producer.get(transpose1.input[0])
    if reshape_3d is None or reshape_3d.op_type != "Reshape":
        return None

    add_node = producer.get(reshape_3d.input[0])
    if add_node is None or add_node.op_type != "Add":
        return None

    # Find MatMul feeding the Add
    matmul = None
    for inp in add_node.input:
        p = producer.get(inp)
        if p is not None and p.op_type == "MatMul":
            matmul = p
            break
    if matmul is None:
        return None

    v_activation = matmul.input[0]
    v_weight = matmul.input[1]
    if not is_initializer(v_weight, extractor):
        return None

    v_bias = add_node.input[1] if is_initializer(add_node.input[1], extractor) else add_node.input[0]
    if not is_initializer(v_bias, extractor):
        return None

    # All intermediates must have single consumer
    for node in [matmul, add_node, reshape_3d, transpose1]:
        if len(consumers.get(node.output[0], [])) != 1:
            return None

    input_shape = list(get_shape(v_activation, extractor))
    weight_shape = list(get_shape(v_weight, extractor))
    chain_nodes = [matmul, add_node, reshape_3d, transpose1]
    return v_activation, v_weight, v_bias, input_shape, weight_shape, chain_nodes


def _is_sdmha_v_input(cast_output: str, extractor: onnx.utils.Extractor) -> bool:
    """Check whether *cast_output* feeds input[2] (V) of an SDMHA node."""
    return any(n.op_type == "SDMHA" and len(n.input) >= 3 and n.input[2] == cast_output for n in extractor.graph.node)


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    """Remove Transpose->Unsqueeze->Reshape chain; optionally create SDGemm for V."""
    transpose, _unsqueeze, _reshape, cast = subgraph
    domain = params.get_domain("SDGemmTrans")

    # Verify Transpose perm
    perm = list(onnx.helper.get_node_attr_value(transpose, "perm"))
    if perm != [1, 0, 2]:
        return subgraph, [], None

    source = transpose.input[0]  # [num_heads, seq, head_dim]

    # For V input: try to create SDGemm(trans_head=1)
    if _is_sdmha_v_input(cast.output[0], extractor):
        gemm_result = _try_walk_back_v_gemm(source, extractor)
        if gemm_result is not None:
            v_activation, v_weight, v_bias, v_input_shape, v_weight_shape, v_chain = gemm_result
            v_dtype = get_dtype(v_activation, extractor)

            source_shape = list(get_shape(source, extractor))  # [16, NP, 64]
            seq_dim = source_shape[1]
            heads_first_shape = [1, _NUM_HEADS, seq_dim, _HEAD_DIM]
            mha_output_shape = [1, seq_dim, _NUM_HEADS * _HEAD_DIM]

            new_nodes: list[onnx.NodeProto] = []
            new_tvis: list[onnx.ValueInfoProto] = []

            # Pre-cast activation to bfloat16
            v_pre_out = f"{v_activation}_gemm_pre_{pass_id}"
            v_pre_nodes, v_pre_tvis = add_cast_dtype_to_bfloat16(
                v_activation,
                v_pre_out,
                v_input_shape,
                domain,
                v_dtype,
            )
            new_nodes.extend(v_pre_nodes)
            new_tvis.extend(v_pre_tvis)

            # SDGemm node
            gemm_out = f"v_gemm_out_{pass_id}"
            gemm = onnx.helper.make_node(
                "SDGemm",
                inputs=[v_pre_out, v_weight, v_bias],
                outputs=[gemm_out],
                name=f"v_sdgemm_{pass_id}",
                domain=domain,
            )
            add_attribute(gemm, "input_shape", v_input_shape)
            add_attribute(gemm, "weight_shape", v_weight_shape)
            add_attribute(gemm, "output_shape", mha_output_shape)
            add_attribute(gemm, "head_num", _NUM_HEADS)
            add_attribute(gemm, "trans_head", 1)
            add_attribute(gemm, "in_dtypes", ["bfloat16", "bfp16ebs8", "bfloat16"])
            add_attribute(gemm, "out_dtypes", ["bfloat16"])
            add_attribute(gemm, "bias_enable", True)
            add_attribute(gemm, "ctrl_packet", 1)
            new_nodes.append(gemm)

            # Post-cast SDGemm output
            v_post_out = f"v_gemm_post_{pass_id}"
            v_post_nodes, v_post_tvis = add_cast_bfloat16_to_dtype(
                gemm_out,
                v_post_out,
                heads_first_shape,
                domain,
                v_dtype,
            )
            new_nodes.extend(v_post_nodes)
            new_tvis.extend(v_post_tvis)

            # CastAvx reads from SDGemm post-cast output
            cast.input[0] = v_post_out
            new_nodes.append(cast)
            # Update CastAvx output value_info to 4D
            cast_tvi = onnx.helper.make_tensor_value_info(
                cast.output[0],
                onnx.TensorProto.BFLOAT16,
                heads_first_shape,
            )
            new_tvis.append(cast_tvi)

            # Remove the now-dead V linear chain (MatMul, Add, Reshape, Transpose1)
            remove_ids = {id(n) for n in v_chain}
            graph = extractor.graph
            remaining = [n for n in graph.node if id(n) not in remove_ids]
            del graph.node[:]
            graph.node.extend(remaining)

            return new_nodes, [], new_tvis

    # Default: bypass chain, CastAvx reads directly from source
    source_shape = list(get_shape(source, extractor))  # [16, NP, 64]
    seq_dim = source_shape[1]
    heads_first_shape = [1, _NUM_HEADS, seq_dim, _HEAD_DIM]

    cast.input[0] = source
    # Update CastAvx output value_info to 4D [1, heads, seq, head_dim]
    cast_tvi = onnx.helper.make_tensor_value_info(
        cast.output[0],
        onnx.TensorProto.BFLOAT16,
        heads_first_shape,
    )
    return [cast], [], [cast_tvi]


PATTERN = ["Transpose(?, a1)", "Unsqueeze(a1, a2)", "Reshape(a2, a3)", "CastAvx(a3, a4)"]
REPLACEMENT = replacement
