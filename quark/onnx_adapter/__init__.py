#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

# Import passes module to trigger automatic registration of all passes
# This ensures passes are registered before Engine.initialize() is called
from . import passes  # noqa: F401
from .api import onnx_adapter
from .engine import Engine
from .onnx_adapter_pass import ONNXAdapterPass
from .utils import LoadConfigFromFileOrDict

__all__ = ["ONNXAdapterPass", "Engine", "LoadConfigFromFileOrDict", "onnx_adapter"]
