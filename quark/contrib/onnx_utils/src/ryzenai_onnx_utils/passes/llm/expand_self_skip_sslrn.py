# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass expands a degenerate SkipSimplifiedLayerNormalization(x, x, gamma) that is
preceded by an Add(a, b) → x into a proper SkipSimplifiedLayerNormalization(a, b, gamma).

Some models (e.g. LFM2.5-350M at the last transformer layer) emit a plain Add for the
residual connection, then pass the sum to both inputs of the following SSLN.  This
degenerate self-skip form prevents the SSMLP pattern from matching because the trailing
SSLN does not carry a distinct skip residual in output[3].

After this pass the SSLN has the standard 4-output form:
    [norm_out, "", "", add_out]
where add_out is the original Add result, now exposed as the skip-sum output so that
the SSMLP pattern can bind to it.
"""

import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.typing import PassOutputArgs

from .skipsimplifiedlayernorm import analyze_add_inputs


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    add_node = subgraph[0]
    ssln_node = subgraph[1]

    new_outputs = [
        ssln_node.output[0],  # normalised output (same as before)
    ]
    children = ryzenai_onnx_utils.matcher.find_nodes_by_input(add_node.output[0], extractor.graph)
    if len(children) > 1 or ryzenai_onnx_utils.matcher.is_output_edge_or_adjacent(add_node.output[0], extractor.graph):
        # if there are any other consumers of the Add output, we should keep it
        # otherwise, it can be dropped
        new_outputs.extend(
            [
                "",  # placeholder for optional "mean" output
                "",  # placeholder for optional "invstd" output
                add_node.output[0],  # skip sum
            ]
        )

    matmul_index, feed_forward_index = analyze_add_inputs(add_node, extractor)
    if matmul_index is None or feed_forward_index is None:
        return subgraph, [], None

    new_node = onnx.helper.make_node(
        "SkipSimplifiedLayerNormalization",
        inputs=[
            # main input (e.g. skip residual from preceding SSLN)
            add_node.input[feed_forward_index],
            add_node.input[matmul_index],  # skip input (e.g. down_proj output)
            ssln_node.input[2],  # gamma weights
        ],
        outputs=new_outputs,
        name=ssln_node.name,
        domain=ssln_node.domain,
    )
    ryzenai_onnx_utils.matcher.copy_attributes(ssln_node, new_node)

    return [new_node], [], None


PATTERN = [
    "Add([?,?], [a0])",
    "SkipSimplifiedLayerNormalization([a0,a0,?], [?])",
]
REPLACEMENT = replacement
