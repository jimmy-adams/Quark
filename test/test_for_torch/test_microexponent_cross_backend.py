#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Cross-backend consistency oracle for the MX6 / MX9 quantization formats.

Quark implements these formats twice and independently:

* PyTorch -- :func:`quark.torch.kernel.hw_emulation.hw_emulation_interface.fake_quantize_mx6_mx9`,
  a pure-torch tensor formulation;
* ONNX -- the ``BFPQuantizeDequantize`` custom op with ``bfp_method="to_bfp_prime"``,
  a C++ custom-op kernel.

Nothing previously compared the two. These tests do, and pin the places where they
disagree so that a future change to either side is caught rather than silently absorbed.

Requires ``onnxruntime`` plus the Quark ONNX custom-op library; skipped otherwise.
"""

import os
import tempfile

import numpy as np
import pytest
import torch

onnxruntime = pytest.importorskip("onnxruntime", reason="cross-backend oracle needs onnxruntime")
onnx = pytest.importorskip("onnx", reason="cross-backend oracle needs onnx")

from onnx import helper  # noqa: E402
from onnx.onnx_ml_pb2 import TensorProto  # noqa: E402

from quark.onnx.operators.custom_ops import _COP_BFP_OP_NAME, _COP_DOMAIN, get_library_path  # noqa: E402
from quark.torch.kernel.hw_emulation.hw_emulation_interface import fake_quantize_mx6_mx9  # noqa: E402

# Per-format parameters, written out here rather than imported from
# ``quark.common.data_type``. This file is an oracle, so it carries its own copy of the
# values under test -- importing the constants that the implementations are built from
# would let a typo in them agree with itself.
#
#          (torch quant_bit, onnx bit_width, element mantissa bits)
FORMATS = {
    "mx6": (5, 13, 4),
    "mx9": (8, 16, 7),
}
BLOCK_SIZE = 16
SUB_BLOCK_SIZE = 2
SUB_BLOCK_SHIFT_BITS = 1  # the second-level shift field is one bit wide
PY3_ROUND = 2  # round-half-to-even, matching torch.round


def _custom_ops_available() -> bool:
    try:
        return os.path.exists(get_library_path())
    except Exception:  # pragma: no cover - environment probe only
        return False


requires_custom_ops = pytest.mark.skipif(
    not _custom_ops_available(), reason="Quark ONNX custom-op library is not built"
)


def onnx_mx_qdq(x: np.ndarray, bit_width: int, rounding_mode: int = PY3_ROUND) -> np.ndarray:
    """Quantize-dequantize ``x`` (2-D, blocks along axis 1) via BFPQuantizeDequantize."""
    node = helper.make_node(
        _COP_BFP_OP_NAME,
        ["input"],
        ["out"],
        domain=_COP_DOMAIN,
        bfp_method="to_bfp_prime",
        axis=1,
        bit_width=bit_width,
        block_size=BLOCK_SIZE,
        sub_block_size=SUB_BLOCK_SIZE,
        sub_block_shift_bits=SUB_BLOCK_SHIFT_BITS,
        rounding_mode=rounding_mode,
    )
    graph = helper.make_graph(
        [node],
        "microexponent-oracle",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, None)],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, None)],
    )
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_operatorsetid("", 19)])
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "model.onnx")
        onnx.save(model, path)
        so = onnxruntime.SessionOptions()
        so.register_custom_ops_library(get_library_path())
        session = onnxruntime.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        out: np.ndarray = session.run(None, {"input": x})[0]
        return out


def torch_mx_qdq(x: torch.Tensor, quant_bit: int) -> np.ndarray:
    out: np.ndarray = fake_quantize_mx6_mx9(x, axis=-1, block_size=BLOCK_SIZE, quant_bit=quant_bit).numpy()
    return out


def _max_exponent(values: np.ndarray) -> np.ndarray:
    """Floor-log2 of the largest magnitude along the last axis. All-zero groups give 0."""
    amax = np.abs(values).max(axis=-1)
    exponent: np.ndarray = np.floor(np.log2(np.where(amax == 0, 1.0, amax)))
    return exponent


def sub_block_shift(original: np.ndarray) -> np.ndarray:
    """Per-element second-level shift: how far each sub-block sits below its block.

    Saturates at the width of the shift field, matching both kernels.
    """
    blocks = original.reshape(-1, BLOCK_SIZE)
    sub = blocks.reshape(-1, BLOCK_SIZE // SUB_BLOCK_SIZE, SUB_BLOCK_SIZE)
    shift = np.minimum(_max_exponent(blocks)[:, None] - _max_exponent(sub), (1 << SUB_BLOCK_SHIFT_BITS) - 1)
    per_element: np.ndarray = np.repeat(shift, SUB_BLOCK_SIZE, axis=1)
    return per_element


def element_codes(qdq: np.ndarray, original: np.ndarray, mantissa_bits: int) -> np.ndarray:
    """Recover per-element integer codes from a dequantized tensor.

    Codes are expressed in units of the step the element is actually encoded against --
    the *sub-block* step, which halves for each second-level shift. Normalizing by the
    block step instead would report a shifted sub-block's codes at half magnitude, hiding
    codes too wide for the element field behind an arithmetic artefact.
    """
    e_max = _max_exponent(original.reshape(-1, BLOCK_SIZE))
    step = 2.0 ** (e_max[:, None] - sub_block_shift(original) + 1 - mantissa_bits)
    codes: np.ndarray = np.abs(qdq.reshape(-1, BLOCK_SIZE)) / step
    return codes


def sample_tensor(seed: int = 0, rows: int = 64, cols: int = 256) -> torch.Tensor:
    torch.manual_seed(seed)
    return torch.randn(rows, cols).float()


@requires_custom_ops
@pytest.mark.parametrize("fmt", list(FORMATS))
def test_torch_codes_fit_element_width_on_unshifted_sub_blocks(fmt: str) -> None:
    """Where no second-level shift applies, torch never exceeds the element field.

    Scoped to unshifted sub-blocks on purpose: torch's clamp is derived from the *block*
    exponent, so it is only tight when the sub-block sits at that exponent. Shifted
    sub-blocks are covered by
    :func:`test_both_backends_exceed_element_width_when_sub_block_shifts`.
    """
    quant_bit, _, mantissa_bits = FORMATS[fmt]
    x = sample_tensor()
    xn = x.numpy()
    codes = element_codes(torch_mx_qdq(x, quant_bit), xn, mantissa_bits)
    unshifted = codes[sub_block_shift(xn) == 0]
    limit = 2**mantissa_bits - 1
    assert unshifted.max() <= limit + 1e-6, f"torch {fmt} emitted |code|={unshifted.max()} > {limit}"


@requires_custom_ops
@pytest.mark.parametrize("fmt", list(FORMATS))
@pytest.mark.parametrize("rounding_mode", [0, 1, 2])
def test_torch_matches_onnx_except_round_up_overflow(fmt: str, rounding_mode: int) -> None:
    """Torch and ONNX agree bit-exactly wherever ONNX stays inside the element width.

    Every observed mismatch has the same single cause: on a round-up that carries the code
    one step past the widest representable value, the ONNX kernel emits it instead of
    clamping. See :func:`test_onnx_round_up_can_exceed_element_width`.
    """
    quant_bit, bit_width, mantissa_bits = FORMATS[fmt]
    x = sample_tensor()
    xn = x.numpy()
    t = torch_mx_qdq(x, quant_bit)
    o = onnx_mx_qdq(xn, bit_width, rounding_mode)

    mismatch = t != o
    if not mismatch.any():
        return
    onnx_codes = element_codes(o, xn, mantissa_bits).reshape(o.shape)
    overflowed = np.isclose(onnx_codes, 2**mantissa_bits)
    unexplained = mismatch & ~overflowed
    assert not unexplained.any(), (
        f"{fmt}: {int(unexplained.sum())} torch/ONNX mismatches are not explained by the known ONNX round-up overflow"
    )


@requires_custom_ops
@pytest.mark.parametrize("fmt", list(FORMATS))
def test_onnx_round_up_can_exceed_element_width(fmt: str) -> None:
    """Pin an ONNX-only defect: it can emit a code one step too wide with no shift applied.

    ``round_bits`` in the CPU kernel bounds the rounded mantissa at ``(1 << (m + 1)) - 1``,
    which is one bit wider than the element field can hold, so an input just under the block
    maximum rounds up to a code the format cannot represent. Torch clamps here and is
    correct; this divergence is what the mismatches in the agreement test are made of.

    Scoped to unshifted sub-blocks so it isolates the ONNX-only half of the picture. The
    shifted half, where *both* backends overflow, is
    :func:`test_both_backends_exceed_element_width_when_sub_block_shifts`.

    Asserted rather than xfailed because the divergence is currently real; if the ONNX
    kernel is fixed, this test fails and should be deleted along with the ``overflowed``
    escape hatch in the agreement test above.
    """
    _, bit_width, mantissa_bits = FORMATS[fmt]
    x = sample_tensor()
    xn = x.numpy()
    codes = element_codes(onnx_mx_qdq(xn, bit_width), xn, mantissa_bits)
    unshifted = codes[sub_block_shift(xn) == 0]
    assert np.isclose(unshifted.max(), 2**mantissa_bits), (
        f"ONNX {fmt} max |code| on unshifted sub-blocks is {unshifted.max()}, expected the "
        f"known overflow value {2**mantissa_bits}; the kernel may have been fixed"
    )


@requires_custom_ops
@pytest.mark.parametrize("fmt", list(FORMATS))
def test_both_backends_exceed_element_width_when_sub_block_shifts(fmt: str) -> None:
    """Pin a defect the two backends share, and therefore hide from each other.

    A sub-block that takes the second-level shift is encoded against a step half the block's,
    so its codes may run to ``2^m`` -- one past the element field -- while both kernels bound
    them against the *block* step and let it through. Torch's clamp comes from the block
    exponent (``quant_max`` works out to ``2^(m + shift) - 1``); the ONNX kernel bounds the
    mantissa the same way. They are wrong identically, so cross-backend agreement cannot see
    this: the two over-field masks are asserted equal below precisely to show that.

    Consequence for PR 6: a packed layout sized at ``m + 1`` bits per element cannot hold
    what either backend currently emits on shifted sub-blocks.
    """
    quant_bit, bit_width, mantissa_bits = FORMATS[fmt]
    x = sample_tensor()
    xn = x.numpy()
    shifted = sub_block_shift(xn) > 0
    limit = 2**mantissa_bits - 1

    torch_codes = element_codes(torch_mx_qdq(x, quant_bit), xn, mantissa_bits)
    onnx_codes = element_codes(onnx_mx_qdq(xn, bit_width), xn, mantissa_bits)

    assert np.isclose(torch_codes[shifted].max(), 2**mantissa_bits), (
        f"torch {fmt} max |code| on shifted sub-blocks is {torch_codes[shifted].max()}, "
        f"expected the known overflow value {2**mantissa_bits}; the kernel may have been fixed"
    )
    assert np.isclose(onnx_codes[shifted].max(), 2**mantissa_bits), (
        f"ONNX {fmt} max |code| on shifted sub-blocks is {onnx_codes[shifted].max()}, "
        f"expected the known overflow value {2**mantissa_bits}; the kernel may have been fixed"
    )
    np.testing.assert_array_equal(
        (torch_codes > limit + 1e-6) & shifted,
        (onnx_codes > limit + 1e-6) & shifted,
        err_msg=f"{fmt}: the two backends no longer overflow the element field in the same places",
    )


@requires_custom_ops
@pytest.mark.parametrize("fmt", list(FORMATS))
def test_zero_and_uniform_blocks_agree(fmt: str) -> None:
    """Degenerate blocks that the packing code must also survive."""
    quant_bit, bit_width, _ = FORMATS[fmt]
    cases = {
        "all zero": torch.zeros(1, BLOCK_SIZE),
        "single outlier": torch.cat([torch.tensor([[1e6]]), torch.full((1, BLOCK_SIZE - 1), 1e-6)], dim=1),
        "uniform": torch.full((1, BLOCK_SIZE), 3.0e38),
        "power of two": torch.full((1, BLOCK_SIZE), 0.25),
    }
    for name, x in cases.items():
        x = x.float()
        np.testing.assert_array_equal(
            torch_mx_qdq(x, quant_bit), onnx_mx_qdq(x.numpy(), bit_width), err_msg=f"{fmt} / {name}"
        )


@requires_custom_ops
@pytest.mark.parametrize("fmt", list(FORMATS))
def test_documented_special_value_divergences(fmt: str) -> None:
    """Subnormals and non-finite inputs diverge by design; pin the current behaviour.

    The ONNX kernel flushes subnormals to zero, converts +/-Inf to NaN, and NaNs an entire
    block once its shared exponent saturates. The torch kernel only applies ``nan_to_num``
    when deriving the block exponent, so non-finite inputs propagate per element instead.
    Callers must not rely on either behaviour.
    """
    quant_bit, bit_width, _ = FORMATS[fmt]

    subnormal = torch.full((1, BLOCK_SIZE), 1e-40, dtype=torch.float32)
    assert np.all(onnx_mx_qdq(subnormal.numpy(), bit_width) == 0.0), "ONNX should flush subnormals"

    non_finite = torch.tensor([[float("inf"), float("nan"), -float("inf")] + [1.0] * (BLOCK_SIZE - 3)])
    o = onnx_mx_qdq(non_finite.numpy(), bit_width)
    t = torch_mx_qdq(non_finite, quant_bit)
    assert np.all(np.isnan(o)), "ONNX should NaN the whole block when the shared exponent is 0xff"
    assert np.isfinite(t[0, 3:]).all(), "torch should leave the finite tail of the block finite"
