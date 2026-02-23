# Copyright (C) 2024 - 2025 Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import onnx

import ryzenai_onnx_utils.matcher


def _broadcast_two(a: tuple[int | str, ...], b: tuple[int | str, ...]) -> tuple[int | str, ...]:
    # Best-effort ONNX broadcast with symbolic dims support.
    if len(a) < len(b):
        a = (1,) * (len(b) - len(a)) + a
    elif len(b) < len(a):
        b = (1,) * (len(a) - len(b)) + b

    out: list[int | str] = []
    for da, db in zip(a, b, strict=False):
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        elif isinstance(da, str) and isinstance(db, int):
            # Symbolic dim could match the concrete dim at runtime.
            out.append(da)
        elif isinstance(da, int) and isinstance(db, str):
            out.append(db)
        elif isinstance(da, str) and isinstance(db, str):
            # Mismatched symbols; keep the left dim as a stable best-effort.
            out.append(da)
        else:
            # Both ints, neither is 1. This is either a real broadcast mismatch or
            # incomplete upstream shape info; keep the larger dim to stay monotonic.
            out.append(int(max(da, db)))
    return tuple(out)


def infer_outputs(node: onnx.NodeProto, extractor: onnx.utils.Extractor) -> None:
    activation_shapes = ryzenai_onnx_utils.matcher.get_shapes(node.input, extractor)
    if not activation_shapes:
        return

    out_shape = activation_shapes[0]
    for s in activation_shapes[1:]:
        out_shape = _broadcast_two(out_shape, s)

    dtype = ryzenai_onnx_utils.matcher.get_dtype(node.input[0], extractor)
    tvi = onnx.helper.make_tensor_value_info(node.output[0], dtype, out_shape)
    extractor.vimap[node.output[0]] = tvi
