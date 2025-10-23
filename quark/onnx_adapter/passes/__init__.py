#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from .onnx_convert_opset_version import ONNXConvertOpsetVersionPass

# TODO All passes will be named as quark/onnx_adapter/passes/___pass_*.py. For example, onnx_convert_opset_version will be renamed to ___pass_onnx_convert_opset_version.py. This makes it easier to perform unified dynamic imports later.
__all__ = ["ONNXConvertOpsetVersionPass"]
