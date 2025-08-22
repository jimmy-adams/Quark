# Copyright (c) 2024 Advanced Micro Devices, Inc.

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import onnx


def op(name: str, node: onnx.NodeProto, _extractor: onnx.utils.Extractor) -> bool:
    return node.op_type == name
