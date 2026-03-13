# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

import onnx

import ryzenai_onnx_utils
from ryzenai_onnx_utils.typing import PassOutputArgs


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    # the ORT EliminateIdentity pass has some more constraints on when to remove
    # but we remove indiscriminately based on the models we've observed.
    return [], [], None


PATTERN = ["Identity(?, ?)"]
REPLACEMENT = replacement
