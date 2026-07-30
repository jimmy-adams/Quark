#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import numpy as np
import pytest

from quark.onnx.algorithm.mprecision.metric_funcs import (
    evaluate_fn_adapter,
    l2_metric,
    resolve_metric_fn,
)


def _make_out(val: float) -> list[list[np.ndarray]]:
    return [[np.array([val], dtype=np.float32)]]


def test_l2_metric_identical_outputs_is_zero():
    out = _make_out(1.0)
    assert l2_metric(out, out) == pytest.approx(0.0)


def test_l2_metric_different_outputs_is_positive():
    # float=[1.0], quant=[2.0] → norm([1.0]-[2.0]) = norm([-1.0]) = 1.0
    float_out = _make_out(1.0)
    quant_out = _make_out(2.0)
    assert l2_metric(float_out, quant_out) == pytest.approx(1.0, abs=1e-6)


def test_l2_metric_multi_element_array():
    # float=[3.0, 4.0], quant=[0.0, 0.0] → norm([3, 4]) = 5.0
    float_out = [[np.array([3.0, 4.0], dtype=np.float32)]]
    quant_out = [[np.array([0.0, 0.0], dtype=np.float32)]]
    assert l2_metric(float_out, quant_out) == pytest.approx(5.0, abs=1e-6)


def test_l2_metric_raises_on_mismatched_sample_count():
    float_out = [_make_out(1.0)[0], _make_out(2.0)[0]]
    quant_out = [_make_out(1.0)[0]]
    with pytest.raises(ValueError, match="same number of samples"):
        l2_metric(float_out, quant_out)


def test_l2_metric_empty_lists_returns_zero():
    assert l2_metric([], []) == pytest.approx(0.0)


def test_evaluate_fn_adapter_higher_is_better_converted():
    # evaluate_fn returns 0.9 for float, 0.7 for quant → distance = 0.2
    def evaluate_fn(outputs):
        return float(outputs[0][0][0])

    adapted = evaluate_fn_adapter(evaluate_fn)
    float_out = _make_out(0.9)
    quant_out = _make_out(0.7)
    result = adapted(float_out, quant_out)
    assert result == pytest.approx(0.2, abs=1e-5)


def test_resolve_metric_fn_defaults_to_l2():
    fn = resolve_metric_fn(None, None)
    out = _make_out(0.0)
    # l2 of identical is 0
    assert fn(out, out) == pytest.approx(0.0)


def test_resolve_metric_fn_raises_when_both_given():
    with pytest.raises(ValueError, match="mutually exclusive"):
        resolve_metric_fn(lambda a, b: 0.0, lambda x: 0.0)


def test_resolve_metric_fn_uses_distance_fn_when_given():
    def custom(float_out, quant_out):
        return 42.0

    fn = resolve_metric_fn(metric_distance_fn=custom, metric_evaluate_fn=None)
    assert fn(_make_out(1.0), _make_out(2.0)) == pytest.approx(42.0)


def test_resolve_metric_fn_wraps_evaluate_fn():
    fn = resolve_metric_fn(metric_distance_fn=None, metric_evaluate_fn=lambda o: float(o[0][0][0]))
    float_out = _make_out(0.8)
    quant_out = _make_out(0.6)
    assert fn(float_out, quant_out) == pytest.approx(0.2, abs=1e-5)
