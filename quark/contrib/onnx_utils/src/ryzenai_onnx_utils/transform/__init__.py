# Copyright (c) 2024 Advanced Micro Devices, Inc.

import contextlib

__all__ = []

with contextlib.suppress(ImportError):
    from .dd import build_dd_node

    __all__.append("build_dd_node")
