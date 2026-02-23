# Copyright (C) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import numpy as np
import onnx

import ryzenai_onnx_utils.matcher


def _as_1d_array(v: object) -> np.ndarray | None:
    if isinstance(v, np.ndarray):
        return v.reshape(-1)
    if isinstance(v, list | tuple):
        return np.asarray(v).reshape(-1)
    if isinstance(v, np.generic):
        return np.asarray(v).reshape(-1)
    return None


def infer_outputs(node: onnx.NodeProto, extractor: onnx.utils.Extractor) -> None:
    input_shape = ryzenai_onnx_utils.matcher.get_shape(node.input[0], extractor)
    rank = len(input_shape)
    base = node.output[0] if node.output else (node.name or "resize")

    sizes_name = node.input[3] if len(node.input) > 3 else ""
    scales_name = node.input[2] if len(node.input) > 2 else ""

    out_shape: list[int | str] | None = None

    if sizes_name:
        try:
            sizes = ryzenai_onnx_utils.matcher.get_initializer_or_const(sizes_name, extractor)
        except Exception:
            sizes = None
        sizes_arr = _as_1d_array(sizes)
        if sizes_arr is not None and sizes_arr.size == rank:
            out_shape = [int(x) for x in sizes_arr.tolist()]

    if out_shape is None and scales_name:
        try:
            scales = ryzenai_onnx_utils.matcher.get_initializer_or_const(scales_name, extractor)
        except Exception:
            scales = None
        scales_arr = _as_1d_array(scales)
        if scales_arr is not None and scales_arr.size == rank:
            out_shape = []
            for i, (d, s) in enumerate(zip(input_shape, scales_arr.tolist(), strict=True)):
                try:
                    sf = float(s)
                except (TypeError, ValueError):
                    sf = None
                if sf is None:
                    out_shape.append(f"{base}__resize_dim{i}")
                elif isinstance(d, int):
                    out_shape.append(int(round(d * sf)))
                elif sf == 1.0:
                    out_shape.append(d)
                else:
                    out_shape.append(f"{base}__resize_dim{i}")

    if out_shape is None:
        # Best-effort: preserve rank so the wavefront can progress.
        out_shape = [f"{base}__resize_dim{i}" for i in range(rank)]

    dtype = ryzenai_onnx_utils.matcher.get_dtype(node.input[0], extractor)
    tvi = onnx.helper.make_tensor_value_info(node.output[0], dtype, out_shape)
    extractor.vimap[node.output[0]] = tvi
