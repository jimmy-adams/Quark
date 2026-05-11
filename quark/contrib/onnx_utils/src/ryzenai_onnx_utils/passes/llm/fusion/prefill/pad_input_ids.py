# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass pads the input_ids to a fixed length for prefill fusion. The input is
padded at runtime based on the values in the DD metajson.
"""

import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.passes import global_pass
from ryzenai_onnx_utils.transform import hybrid_llm


@global_pass
def add_pad(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> None:
    io_to_pad = hybrid_llm.get_input_ids_name(extractor.graph, params.attributes)
    new_input_name = f"{io_to_pad}_padded"
    new_node_name = f"{io_to_pad}_padding"

    child_nodes = ryzenai_onnx_utils.matcher.find_nodes_by_input(io_to_pad, extractor.graph)
    if not child_nodes:
        return
    for node in child_nodes:
        for idx, input_name in enumerate(node.input):
            if input_name == io_to_pad:
                node.input[idx] = new_input_name

    domain = params.get_domain("DynamicPad")
    new_node = onnx.helper.make_node(
        "DynamicPad",
        inputs=[io_to_pad],
        outputs=[new_input_name],
        name=new_node_name,
        domain=domain,
    )

    seq_len_in_shape = False
    output_shape = list(ryzenai_onnx_utils.matcher.get_shape(io_to_pad, extractor))
    for idx, dim in enumerate(output_shape):
        if isinstance(dim, str) and "sequence_length" in dim:
            output_shape[idx] = f"{dim}_padded"
            seq_len_in_shape = True
            break
    assert seq_len_in_shape, f"Expected sequence_length in shape of {io_to_pad}"
    ryzenai_onnx_utils.matcher.add_attribute(new_node, "input_shape", ",".join(str(x) for x in output_shape))
    extractor.graph.node.append(new_node)

    new_tvis = []
    io_dtype = ryzenai_onnx_utils.matcher.get_dtype(io_to_pad, extractor)
    new_tvis.append(onnx.helper.make_tensor_value_info(new_input_name, io_dtype, output_shape))
    # new_tvis.append(onnx.helper.make_tensor_value_info(new_input_name, onnx.TensorProto.INT64, output_shape))
    for tvi in extractor.graph.value_info:
        shape = ryzenai_onnx_utils.matcher.get_shape(tvi)
        dtype = tvi.type.tensor_type.elem_type
        if "sequence_length" in shape:
            new_shape = tuple("sequence_length_padded" if x == "sequence_length" else x for x in shape)
            new_tvis.append(onnx.helper.make_tensor_value_info(tvi.name, dtype, new_shape))
    ryzenai_onnx_utils.matcher.replace_tvis(new_tvis, extractor)


REPLACEMENT = add_pad
PATTERN = []
