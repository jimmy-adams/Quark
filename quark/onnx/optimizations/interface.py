#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from pathlib import Path
from typing import Union

import numpy as np
import onnx
from onnxruntime import GraphOptimizationLevel, InferenceSession, SessionOptions
from onnxruntime.quantization.quant_utils import load_model_with_shape_infer

from quark.shares.utils.import_utils import _is_package_available
from quark.shares.utils.log import ScreenLogger, log_errors

logger = ScreenLogger(__name__)


@log_errors
def optimize_model_using_onnxrt(inp_model: Union[Path, onnx.ModelProto], opt_model_path: Path) -> onnx.ModelProto:
    """
    Generate model that applies graph optimization (constant folding, etc.).
    This is a derivative version of optimize_model in onnxruntime.quantization.quant_utils,
    it supports accepting a ModelProto that is <2GB.

    :param Union[Path, onnx.ModelProto] inp_model: the original onnx model to optimize.
    :param Path opt_model_path: path to the optimized onnx model.

    :return: The optimized onnx model.
    """

    model = inp_model.SerializeToString() if isinstance(inp_model, onnx.ModelProto) else inp_model

    sess_option = SessionOptions()
    sess_option.optimized_model_filepath = opt_model_path.as_posix()
    sess_option.graph_optimization_level = GraphOptimizationLevel.ORT_ENABLE_BASIC
    kwargs = {}
    # This will rename constant initializer names, disable it to make test pass.
    kwargs["disabled_optimizers"] = ["ConstantSharing"]
    _ = InferenceSession(model, sess_option, providers=["CPUExecutionProvider"], **kwargs)

    return load_model_with_shape_infer(opt_model_path)


@log_errors
def optimize_model_using_onnxsim(inp_model: onnx.ModelProto) -> onnx.ModelProto:
    """
    Simplify model using the third-party onnxsim.

    :param onnx.ModelProto inp_model: the original onnx model to optimize.

    :return: The optimized onnx model.
    """

    if not _is_package_available("onnxsim")[0]:
        raise ImportError("The 'onnxsim' is required but not installed. Please install it via 'pip install onnxsim'.")

    from onnxsim import simplify

    opt_model, check = simplify(inp_model)
    assert check, "Simplified the input model but validated failed."

    return opt_model
