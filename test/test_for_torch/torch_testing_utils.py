#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Torch-side bindings of :func:`quark.common.utils.testing_utils.run_op_variants`,
mirroring ``test/test_for_onnx/testing_utils.py``. Pre-stable-ABI migration,
``extensions.stable_abi_proxy`` is absent and the dual-variant check is a
no-op; adopting this wrapper now means bit-exact equivalence turns on
automatically when the migration lands.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Any

from quark.common.utils.testing_utils import run_op_variants as _run_op_variants
from quark.torch.kernel.hw_emulation import extensions


@contextmanager
def _kernel_ext_ctx(target: Any) -> Iterator[None]:
    """Swap ``kernel_ext`` to ``target`` on every module that imported the
    current ``extensions.kernel_ext`` by name; restore on exit. Consumers are
    auto-discovered by identity scan across ``sys.modules`` — no hardcoded list.
    """
    current = extensions.kernel_ext
    swapped = [
        mod for mod in list(sys.modules.values()) if mod is not None and getattr(mod, "kernel_ext", None) is current
    ]
    for mod in swapped:
        mod.kernel_ext = target
    try:
        yield
    finally:
        for mod in swapped:
            mod.kernel_ext = current


def get_stable_torch_ctx() -> AbstractContextManager[None] | None:
    """Swap-to-stable-ABI context, or ``None`` if not loaded."""
    proxy = getattr(extensions, "stable_abi_proxy", None)
    if proxy is None:
        return None
    return _kernel_ext_ctx(proxy)


def get_legacy_torch_ctx() -> AbstractContextManager[None]:
    """Swap-to-legacy context. ``extensions.kernel_ext`` *is* the legacy build
    pre-migration so this self-swaps today; once ``kernel_ext`` becomes a
    proxy, this helper updates to point at the underlying pybind11 module.
    """
    return _kernel_ext_ctx(extensions.kernel_ext)


def run_torch_op_variants(pipeline_fn: Any, *, seed: int = 42) -> Any:
    """Run ``pipeline_fn`` under each loaded variant and assert bit-exact
    equivalence; see :func:`quark.common.utils.testing_utils.run_op_variants`.
    """
    return _run_op_variants(
        pipeline_fn,
        legacy_ctx=get_legacy_torch_ctx(),
        stable_ctx=get_stable_torch_ctx(),
        seed=seed,
    )
