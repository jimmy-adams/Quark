#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Build-time constants for Quark's torch C++ extensions.

Public surface consumed by ``setup.py`` (AOT) and the JIT loaders. Grouped
in one file matching the in-tree convention (``quark/torch/*/constants.py``)
so a future project-wide constants module is a single-file migration.

These are build-time strings (artifact names, compiler defines); they are
*not* user-tunable. Runtime feature flags live in ``quark/torch/utils/constants.py``.
"""

# Shared by AOT and JIT so the stable-ABI floor can't drift between paths.
TORCH_TARGET_VERSION_DEFINE = "-DTORCH_TARGET_VERSION=TORCH_VERSION_2_10_0"

# Dotted name of the AOT-built torch hw_emulation extension (wheel ``_C``).
TORCH_OPS_AOT_NAME = "quark.torch.kernel.hw_emulation._C"

# Dotted name of the AOT-built ONNX custom-ops extension (wheel ``_C``).
ONNX_OPS_AOT_NAME = "quark.onnx.operators.custom_ops._C"

# JIT-only artifact name for the stable-ABI ONNX torch_ops shim; the legacy
# ORT lib ships under ``custom_ops{,_gpu}`` and is owned by build_custom_ops.
ONNX_OPS_JIT_STABLE_ABI_NAME = "quark_custom_ops_stable_abi"

# Windows ``dllimport`` for the ORT C-API; shared by every artifact that
# links ORT headers (legacy ORT lib + ONNX ``_C``).
ORT_WINDOWS_DEFINE = "-DORT_DLL_IMPORT"
