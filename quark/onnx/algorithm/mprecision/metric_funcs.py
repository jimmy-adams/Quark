#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

import numpy as np


class MetricFn(Protocol):
    """Callable measuring quality loss. Lower return value = quantized model closer to float (better)."""

    def __call__(
        self,
        float_out: list[list[np.ndarray[Any, Any]]],
        quant_out: list[list[np.ndarray[Any, Any]]],
    ) -> float: ...


def l2_metric(
    float_out: list[list[np.ndarray[Any, Any]]],
    quant_out: list[list[np.ndarray[Any, Any]]],
) -> float:
    """Mean L2 norm (np.linalg.norm) of element-wise differences, averaged over all
    (sample, output) pairs.  Matches the ``average_L2`` formula used in
    ``quark.onnx.algorithm.finetuning.onnx_evaluate``:
    ``np.linalg.norm(float_arr.astype(float32) - quant_arr.astype(float32))``
    averaged across all samples and outputs.

    Returns 0.0 when both lists are empty.
    Raises ValueError when the two lists have different lengths.
    """
    if len(float_out) != len(quant_out):
        raise ValueError(
            f"float_out and quant_out must have the same number of samples, got {len(float_out)} vs {len(quant_out)}."
        )
    total = 0.0
    count = 0
    for f_sample, q_sample in zip(float_out, quant_out, strict=False):
        for f_arr, q_arr in zip(f_sample, q_sample, strict=False):
            f = np.array(f_arr, dtype=np.float32)
            q = np.array(q_arr, dtype=np.float32)
            total += float(np.linalg.norm(f - q))
            count += 1
    return total / count if count > 0 else 0.0


def evaluate_fn_adapter(evaluate_fn: Callable[..., float]) -> MetricFn:
    """
    Wraps a higher-is-better evaluate_fn(model_out) -> float into a MetricFn.
    Returns evaluate(float_out) - evaluate(quant_out); lower = better convention preserved.
    """

    def _adapted(
        float_out: list[list[np.ndarray[Any, Any]]],
        quant_out: list[list[np.ndarray[Any, Any]]],
    ) -> float:
        return evaluate_fn(float_out) - evaluate_fn(quant_out)

    return _adapted


def resolve_metric_fn(
    metric_distance_fn: MetricFn | None,
    metric_evaluate_fn: Callable[..., float] | None,
) -> MetricFn:
    """
    Select the active metric function from config.
    Raises ValueError if both callables are provided (they are mutually exclusive).
    Defaults to l2_metric when neither is given.
    """
    if metric_distance_fn is not None and metric_evaluate_fn is not None:
        raise ValueError("metric_distance_fn and metric_evaluate_fn are mutually exclusive; provide at most one.")
    if metric_evaluate_fn is not None:
        return evaluate_fn_adapter(metric_evaluate_fn)
    if metric_distance_fn is not None:
        return metric_distance_fn
    return l2_metric
