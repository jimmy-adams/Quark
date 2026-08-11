#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""
AMD Quark - Speculative Decoding (EAGLE-3)
==========================================

An end-to-end, AMD/ROCm-native pipeline to train EAGLE-3 draft models from
scratch, synthesize on-policy training data, export to Hugging Face format,
deploy on vLLM, and evaluate acceptance length + per-GPU throughput.

The public surface mirrors the design document and is intentionally small::

    import quark.experimental.speculative_decoding as qsd

    spec_model = qsd.convert(target, spec_cfg={...})   # target -> EAGLE-3 spec model
    qsd.train(spec_model, data_cfg=..., train_cfg=...)  # cold-start training
    qsd.export_hf(spec_model, "release/draft_hf")       # vLLM-loadable EAGLE-3 draft

Status
------
``export_hf`` emits a draft in vLLM's ``LlamaForCausalLMEagle3`` format
(architecture + weight key names + shapes validated byte-for-byte against a
known-good draft), so exports load directly into a vLLM speculative serve. The
native ``qsd.train`` path (single-GPU, online extraction) is format-validated;
the fully GPU-validated, reproducible end-to-end recipe (data -> train -> serve
-> measured speedup) is the runnable ``examples/experimental/speculative_decoding``
example, which drives the proven TorchSpec streaming trainer and is where
multi-GPU training lives.

    qsd.data.synthesize(...)          # on-policy data generation
    qsd.eval.acceptance(...)          # AL@NST + per-position acceptance
    qsd.eval.throughput_sweep(...)    # per-GPU tokens/s sweep

Everything is also drivable from YAML recipes + CLI dotlist overrides through
:func:`quark.experimental.speculative_decoding.run.run_from_config`.
"""

from quark.experimental.speculative_decoding import (
    data,  # noqa: F401  (submodule access: qsd.data.*)
    eval,  # noqa: F401  (submodule access: qsd.eval.*)
    export,  # noqa: F401  (submodule access: qsd.export.*)
)
from quark.experimental.speculative_decoding.config import (
    DataConfig,
    EagleArchitectureConfig,
    SpecConfig,
    TrainConfig,
)
from quark.experimental.speculative_decoding.convert import SpecModel, convert
from quark.experimental.speculative_decoding.export.export_hf import export_hf
from quark.experimental.speculative_decoding.training.trainer import train

__all__ = [
    "convert",
    "SpecModel",
    "train",
    "export_hf",
    "SpecConfig",
    "EagleArchitectureConfig",
    "DataConfig",
    "TrainConfig",
    "data",
    "eval",
    "export",
]

__version__ = "0.1.0"
