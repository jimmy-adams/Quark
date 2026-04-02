# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

import logging

import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.passes import global_pass
from ryzenai_onnx_utils.typing import PatternType

_logger = logging.getLogger(__name__)


@global_pass
def tea_caching(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> None:
    graph = extractor.graph
    # for the sd3, sd3.5, and flux1 model, this tensor name is fixed.
    # This tensor is the first norm1 output before the mha.
    norm1_output = "/transformer_blocks.0/norm1/Add_2_output_0"

    graph_output_to_remove = [x.name for x in graph.output]
    for index, _output in enumerate(graph_output_to_remove):
        del graph.output[index]
    graph.output.append(onnx.ValueInfoProto(name=norm1_output))


PATTERN: PatternType = []
REPLACEMENT = tea_caching
