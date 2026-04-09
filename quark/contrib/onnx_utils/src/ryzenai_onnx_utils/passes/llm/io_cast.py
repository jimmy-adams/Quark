# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
This pass replaces MatMul nodes with a custom op for MatMul.
"""

import logging

import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.passes import global_pass

_logger = logging.getLogger(__name__)


def string_to_onnx_dtype(s: str) -> int:
    s = s.strip()
    try:
        return onnx.TensorProto.DataType.Value(s.upper())
    except Exception as e:
        raise ValueError(f"Unknown dtype string: {s}") from e


def add_input_cast(name: str, dtype, domain: str, extractor: onnx.utils.Extractor):
    source_dtype = ryzenai_onnx_utils.matcher.get_dtype(name, extractor)
    source_dtype_str = onnx.TensorProto.DataType.Name(source_dtype).lower()
    consumers = ryzenai_onnx_utils.matcher.find_nodes_by_input(name, extractor.graph)
    for consumer in consumers:
        for idx, input_name in enumerate(consumer.input):
            if input_name == name:
                consumer.input[idx] = f"{name}_{source_dtype_str}"

    target_dtype = string_to_onnx_dtype(dtype)
    if source_dtype == target_dtype:
        return
    cast_node = onnx.helper.make_node(
        "CastAvx",
        inputs=[name],
        outputs=[f"{name}_{source_dtype_str}"],
        name=f"Cast_{name}_to_{source_dtype_str}",
        to=source_dtype,
        domain=domain,
    )
    extractor.graph.node.append(cast_node)
    new_tvis = []
    new_tvis.append(
        ryzenai_onnx_utils.matcher.build_tvi(name, extractor, dtype=source_dtype, name=f"{name}_{source_dtype_str}")
    )

    new_tvis.append(ryzenai_onnx_utils.matcher.build_tvi(name, extractor, dtype=target_dtype))
    ryzenai_onnx_utils.matcher.replace_tvis(new_tvis, extractor)

    ryzenai_onnx_utils.matcher.remove_graph_inputs([name], extractor.graph)
    extractor.graph.input.append(new_tvis[-1])


@global_pass
def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> None:
    io_casts: dict[str, str] = params.attributes.get("io_cast", {})
    for name, dtype in io_casts.items():
        if ryzenai_onnx_utils.matcher.is_input_edge(name, extractor.graph):
            add_input_cast(name, dtype.lower(), params.get_domain("CastAvx"), extractor)
        elif ryzenai_onnx_utils.matcher.is_output_edge(name, extractor.graph):
            raise NotImplementedError("Output edge cast is not implemented yet.")
        else:
            _logger.warning(f"Name {name} in io_cast is neither an input nor an output. Skipping.")


REPLACEMENT = replacement
PATTERN = []
