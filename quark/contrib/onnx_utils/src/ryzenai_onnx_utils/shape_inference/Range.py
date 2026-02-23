# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import math

import numpy as np
import onnx

import ryzenai_onnx_utils.matcher


def _maybe_get_scalar(name: str, extractor: onnx.utils.Extractor) -> float | int | None:
    try:
        v = ryzenai_onnx_utils.matcher.get_initializer_or_const(name, extractor)
    except Exception:
        return None
    if isinstance(v, np.ndarray):
        if v.size != 1:
            return None
        v = v.reshape(-1)[0]
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, int | float):
        return v
    return None


def infer_outputs(node: onnx.NodeProto, extractor: onnx.utils.Extractor) -> None:
    # Range(start, limit, delta) produces a 1D tensor.
    dtype = ryzenai_onnx_utils.matcher.get_dtype(node.input[0], extractor)

    start = _maybe_get_scalar(node.input[0], extractor)
    limit = _maybe_get_scalar(node.input[1], extractor) if len(node.input) > 1 else None
    delta = _maybe_get_scalar(node.input[2], extractor) if len(node.input) > 2 else None

    out_shape: list[int | str]
    if start is None or limit is None or delta is None or float(delta) == 0.0:
        base = node.output[0] if node.output else (node.name or "range")
        out_shape = [f"{base}__range_len"]
    else:
        s = float(start)
        lim = float(limit)
        d = float(delta)
        n = (
            (0 if lim <= s else int(math.ceil((lim - s) / d)))
            if d > 0
            else (0 if lim >= s else int(math.ceil((s - lim) / (-d))))
        )
        out_shape = [int(max(0, n))]

    tvi = onnx.helper.make_tensor_value_info(node.output[0], dtype, out_shape)
    extractor.vimap[node.output[0]] = tvi
