# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

import contextlib
import logging

import onnx

import ryzenai_onnx_utils.matcher
from ryzenai_onnx_utils.passes import global_pass
from ryzenai_onnx_utils.typing import PatternType

_logger = logging.getLogger(__name__)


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
        for idx, output in enumerate(node.output):
            if not output:
                continue
            if ryzenai_onnx_utils.matcher.is_output_edge(output, extractor.graph):
                continue
            new_nodes.append(
                onnx.helper.make_node(
                    "Identity",
                    inputs=[output],
                    outputs=[f"{output}_identity"],
                    name=f"{node.name}_identity_{idx}",
                )
            )
            # this pass can run before type inference so some values may not have types
            # if so, continue anyway
            with contextlib.suppress(ValueError):
                dtype = ryzenai_onnx_utils.matcher.get_dtype(output, extractor)
                new_tvis.append(ryzenai_onnx_utils.matcher.build_tvi(output, extractor, f"{output}_identity", dtype))

            children = ryzenai_onnx_utils.matcher.find_nodes_by_input(output, extractor.graph)
            for child in children:
                for idx, input_name in enumerate(child.input):
                    if input_name == output:
                        child.input[idx] = f"{output}_identity"

    extractor.graph.node.extend(new_nodes)
    ryzenai_onnx_utils.matcher.replace_tvis(new_tvis, extractor)


PATTERN: PatternType = []
REPLACEMENT = replacement
