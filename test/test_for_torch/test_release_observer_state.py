#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Unit tests for ModelQuantizer's observer release orchestration (issue #5413).

These tests pin two pieces of behavior that were uncovered by existing tests:

1. ``_release_remaining_observer_state`` walks every QuantMixin sub-module's
   weight and bias quantizers (including each stage of a SequentialQuantize)
   and calls ``release_calibration_state`` on each observer.

2. The in-calibration-loop release skips first-stage SequentialQuantize
   sub-quantizers whose immediate sibling has ``is_scale_quant=True``, because
   ``realign_first_stage_block_scales_after_calibration`` still needs the
   per-block observer.amax for those.
"""

import torch.nn as nn

from quark.torch.quantization.api import ModelQuantizer


class _TrackingObserver:
    """Minimal observer fake; we only care that release_calibration_state ran."""

    def __init__(self):
        self.released = 0

    def release_calibration_state(self):
        self.released += 1


class _FakeSubQuantizer:
    """Stand-in for ScaledFakeQuantize / sub-stage of SequentialQuantize."""

    def __init__(self, is_scale_quant: bool = False):
        self.observer = _TrackingObserver()
        self.is_scale_quant = is_scale_quant


class _FakeSequentialQuantize:
    """Stand-in for SequentialQuantize: not a ScaledFakeQuantize / NonScaledFakeQuantize,
    so the isinstance branch falls through to the iteration path. Iterable + len()
    + getitem matches what the release loop needs."""

    def __init__(self, stages: list[_FakeSubQuantizer]):
        self._stages = stages

    def __iter__(self):
        return iter(self._stages)

    def __len__(self) -> int:
        return len(self._stages)

    def __getitem__(self, idx: int) -> _FakeSubQuantizer:
        return self._stages[idx]


class _ModuleWithQuantizer(nn.Module):
    def __init__(self, weight_quantizer, bias_quantizer=None):
        super().__init__()
        self._weight_quantizer = weight_quantizer
        self._bias_quantizer = bias_quantizer


def test_release_remaining_observer_state_walks_all_stages_of_sequential():
    """All sub-stages of a SequentialQuantize-like weight quantizer must be released."""
    sub0 = _FakeSubQuantizer(is_scale_quant=False)
    sub1 = _FakeSubQuantizer(is_scale_quant=True)
    sub2 = _FakeSubQuantizer(is_scale_quant=False)
    seq = _FakeSequentialQuantize([sub0, sub1, sub2])
    model = _ModuleWithQuantizer(weight_quantizer=seq)

    ModelQuantizer._release_remaining_observer_state(None, model)

    assert sub0.observer.released == 1
    assert sub1.observer.released == 1
    assert sub2.observer.released == 1


def test_release_remaining_observer_state_walks_weight_and_bias_quantizers():
    weight_q = _FakeSequentialQuantize([_FakeSubQuantizer(), _FakeSubQuantizer()])
    bias_q = _FakeSequentialQuantize([_FakeSubQuantizer()])
    model = _ModuleWithQuantizer(weight_quantizer=weight_q, bias_quantizer=bias_q)

    ModelQuantizer._release_remaining_observer_state(None, model)

    assert all(s.observer.released == 1 for s in weight_q)
    assert bias_q[0].observer.released == 1


def test_release_remaining_observer_state_tolerates_modules_without_quantizers():
    """Plain nn.Modules without _weight_quantizer/_bias_quantizer attrs must not raise."""
    seq = _FakeSequentialQuantize([_FakeSubQuantizer()])

    container = nn.Module()
    container.plain = nn.Linear(3, 3)  # no quantizer attrs
    container.quantized = _ModuleWithQuantizer(weight_quantizer=seq)

    ModelQuantizer._release_remaining_observer_state(None, container)

    assert seq[0].observer.released == 1


def test_release_remaining_observer_state_tolerates_observer_without_release_method():
    """Mixed observer types: some don't override release_calibration_state. Must not raise."""

    class _NoReleaseObserver:
        pass  # No release_calibration_state attribute.

    sub_no_release = _FakeSubQuantizer()
    sub_no_release.observer = _NoReleaseObserver()
    sub_with_release = _FakeSubQuantizer()

    seq = _FakeSequentialQuantize([sub_no_release, sub_with_release])
    model = _ModuleWithQuantizer(weight_quantizer=seq)

    ModelQuantizer._release_remaining_observer_state(None, model)

    assert sub_with_release.observer.released == 1


# ---------------------------------------------------------------------------
# In-calibration-loop skip behavior: the per-module release that runs inside
# _calibrate_all_params must keep observer.amax alive for the first stage of
# a SequentialQuantize whose next sibling has is_scale_quant=True, because the
# realign pass that runs after calibration still reads it.
#
# Rather than spinning up the full ModelQuantizer.quantize_model pipeline, we
# replicate the exact skip logic from api.py here and verify it matches the
# behavior asserted in the inline comment.
# ---------------------------------------------------------------------------


def _run_inloop_release(quantizer):
    """Replicate the per-module release loop body from
    ModelQuantizer._calibrate_all_params (api.py ~line 740)."""
    from quark.torch.quantization.tensor_quantize import NonScaledFakeQuantize, ScaledFakeQuantize

    if quantizer is None:
        return
    if isinstance(quantizer, ScaledFakeQuantize | NonScaledFakeQuantize):
        sub_pairs = [(quantizer, None)]
    else:
        sub_pairs = [
            (quantizer[i], quantizer[i + 1] if i + 1 < len(quantizer) else None) for i in range(len(quantizer))
        ]
    for sub, next_sub in sub_pairs:
        if next_sub is not None and getattr(next_sub, "is_scale_quant", False):
            continue
        observer = getattr(sub, "observer", None)
        if observer is not None and hasattr(observer, "release_calibration_state"):
            observer.release_calibration_state()


def test_inloop_release_skips_first_stage_when_next_sibling_is_scale_quant():
    """First-stage observer.amax must survive when the next stage is a scale-quant
    so realign_first_stage_block_scales_after_calibration can still read it."""
    first_stage = _FakeSubQuantizer(is_scale_quant=False)
    scale_quant_stage = _FakeSubQuantizer(is_scale_quant=True)
    seq = _FakeSequentialQuantize([first_stage, scale_quant_stage])

    _run_inloop_release(seq)

    # First stage skipped because next sibling is_scale_quant=True.
    assert first_stage.observer.released == 0
    # Last stage has no next sibling — always released.
    assert scale_quant_stage.observer.released == 1


def test_inloop_release_releases_first_stage_when_next_sibling_is_not_scale_quant():
    first_stage = _FakeSubQuantizer(is_scale_quant=False)
    second_stage = _FakeSubQuantizer(is_scale_quant=False)
    seq = _FakeSequentialQuantize([first_stage, second_stage])

    _run_inloop_release(seq)

    assert first_stage.observer.released == 1
    assert second_stage.observer.released == 1


def test_inloop_release_handles_three_stage_sequential():
    """Middle stage skipped iff its next sibling is_scale_quant. The skip is
    pairwise — non-skipped middle stages still release."""
    stage0 = _FakeSubQuantizer(is_scale_quant=False)
    stage1 = _FakeSubQuantizer(is_scale_quant=False)
    stage2_scale = _FakeSubQuantizer(is_scale_quant=True)
    seq = _FakeSequentialQuantize([stage0, stage1, stage2_scale])

    _run_inloop_release(seq)

    # stage0's next is stage1 (not scale_quant) → released
    assert stage0.observer.released == 1
    # stage1's next is stage2_scale (is_scale_quant) → skipped
    assert stage1.observer.released == 0
    # stage2 is last → released
    assert stage2_scale.observer.released == 1
