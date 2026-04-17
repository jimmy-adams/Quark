# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
Global pass that prepares the sin/cos cache for token fusion.

Scans all RotaryEmbedding nodes in the graph and, for the first one whose
cos/sin cache has a seq-len leading dimension, concatenates cos and sin along
axis=1 into a single ``sin_cos_cache_concat`` tensor of shape
``[batch_size, head_size * 2]``.  If the cache is not already BF16, a Cast node
is appended to produce ``sin_cos_cache_padded`` in BF16.

Note: this assumes that all RoPE nodes share the same cache inputs and that
there's no mix of static and non-static caches.
"""

import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.passes import global_pass
from ryzenai_onnx_utils.typing import PatternType


@global_pass
def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> None:
    new_nodes = []
    new_tvis = []
    for node in extractor.graph.node:
        if node.op_type != "RotaryEmbedding":
            continue

        cos_input = node.input[2]
        sin_input = node.input[3]

        # for token fusion, we can pad the sin/cos cache if it's a function of seq_len
        sin_cos_shape = ryzenai_onnx_utils.matcher.get_shape(cos_input, extractor)
        if sin_cos_shape[0] not in {1, "batch_size"}:
            continue

        dtype = ryzenai_onnx_utils.matcher.get_dtype(cos_input, extractor)
        concat_output = "sin_cos_cache_concat"
        concat = onnx.helper.make_node(
            "Concat",
            inputs=[cos_input, sin_input],
            outputs=[concat_output],
            name=concat_output,
            axis=1,
        )
        new_tvis.append(
            onnx.helper.make_tensor_value_info(
                concat_output,
                dtype,
                (sin_cos_shape[0], sin_cos_shape[1] * 2),
            )
        )
        new_nodes.append(concat)

        if dtype != onnx.TensorProto.BFLOAT16:
            cast = onnx.helper.make_node(
                "Cast",
                inputs=[concat_output],
                outputs=["sin_cos_cache_padded"],
                name="sin_cos_cache_cast",
                to=onnx.TensorProto.BFLOAT16,
            )
            new_nodes.append(cast)
            new_tvis.append(
                onnx.helper.make_tensor_value_info(
                    "sin_cos_cache_padded",
                    onnx.TensorProto.BFLOAT16,
                    (1, sin_cos_shape[1] * 2),
                )
            )
        break  # assuming all RotaryEmbedding nodes share the same cache

    extractor.graph.node.extend(new_nodes)
    ryzenai_onnx_utils.matcher.replace_tvis(new_tvis, extractor)


PATTERN: PatternType = []
REPLACEMENT = replacement
