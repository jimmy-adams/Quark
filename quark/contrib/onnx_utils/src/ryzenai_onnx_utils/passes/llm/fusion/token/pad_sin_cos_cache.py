# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass pads the sin/cos cache to a fixed length for token fusion. This uses
the Expand operator to duplicate the cache such that it has a size of
[total_seq_len, head_size].
"""

import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.typing import PassOutputArgs


def add_pad(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    is_ttft = params.get_bool_attr("is_ttft", False)
    if is_ttft:
        return subgraph, [], None

    cos_input = subgraph[0].input[2]
    sin_input = subgraph[0].input[3]

    # for token fusion, we can pad the sin/cos cache if it's a function of seq_len
    sin_cos_shape = ryzenai_onnx_utils.matcher.get_shape(cos_input, extractor)
    if sin_cos_shape[0] not in {1, "batch_size"}:
        return subgraph, [], None

    tensor_name = "sin_cos_padded_shape"
    padding_exists = ryzenai_onnx_utils.matcher.is_initializer(tensor_name, extractor)
    new_nodes = subgraph
    new_tensors = []
    new_tvis = []
    if not padding_exists:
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

        expand_output = "sin_cos_cache_padded" if dtype == onnx.TensorProto.BFLOAT16 else "sin_cos_cache_padded_cast"

        expand = onnx.helper.make_node(
            "Expand",
            inputs=[concat_output, tensor_name],
            outputs=[expand_output],
            name="sin_cos_cache_expand",
        )

        max_seq_len = ryzenai_onnx_utils.matcher.get_shape("past_key_values.0.key", extractor)[2]
        assert isinstance(max_seq_len, int)

        new_tvis.append(
            onnx.helper.make_tensor_value_info(
                expand_output,
                dtype,
                (max_seq_len, sin_cos_shape[1] * 2),
            )
        )
        new_nodes.append(expand)

        if dtype != onnx.TensorProto.BFLOAT16:
            cast = onnx.helper.make_node(
                "Cast",
                inputs=[expand_output],
                outputs=["sin_cos_cache_padded"],
                name="sin_cos_cache_cast",
                to=onnx.TensorProto.BFLOAT16,
            )
            new_nodes.append(cast)
            new_tvis.append(
                onnx.helper.make_tensor_value_info(
                    "sin_cos_cache_padded",
                    onnx.TensorProto.BFLOAT16,
                    (max_seq_len, sin_cos_shape[1] * 2),
                )
            )

        new_tensors.append(
            onnx.helper.make_tensor(
                name=tensor_name,
                data_type=onnx.TensorProto.INT64,
                dims=(2,),
                vals=[max_seq_len, sin_cos_shape[1] * 2],
            )
        )

        new_tvis.append(
            onnx.helper.make_tensor_value_info(
                tensor_name,
                onnx.TensorProto.INT64,
                (2,),
            )
        )

    return new_nodes, new_tensors, new_tvis


REPLACEMENT = add_pad
PATTERN = [
    "RotaryEmbedding([?,?,?,?], ?)",
]
