#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

# TODO: this is temporary while the submodule persists. Tracked in #2791
try:
    import ryzenai_onnx_utils as onnx_utils
except ModuleNotFoundError:
    import os
    import sys

    sys.path.append(os.path.join(os.path.dirname(__file__), "onnx_utils", "src"))
    import ryzenai_onnx_utils as onnx_utils
