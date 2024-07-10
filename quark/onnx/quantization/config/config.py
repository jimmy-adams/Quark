#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Quark Quantization Config API for ONNX"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Any, List, Union

from onnxruntime.quantization.calibrate import CalibrationMethod
from onnxruntime.quantization.quant_utils import QuantType, QuantFormat

from quark.onnx.quant_utils import PowerOfTwoMethod, VitisQuantType, VitisQuantFormat


@dataclass(eq=True)
class Config:
    """
    A class that encapsulates comprehensive quantization configurations for a machine learning model, allowing for detailed and hierarchical control over quantization parameters across different model components.

    :param QuantizationConfig global_quant_config: Global quantization configuration applied to the entire model unless overridden at the layer level.
    """

    # Global quantization configuration applied to the entire model unless overridden at the layer level.
    global_quant_config: QuantizationConfig


@dataclass(eq=True)
class QuantizationConfig:
    """
        A data class that specifies quantization configurations for different components of a module, allowing hierarchical control over how each tensor type is quantized.
    """
    calibrate_method: Union[CalibrationMethod, PowerOfTwoMethod] = CalibrationMethod.MinMax
    quant_format: Union[QuantFormat, VitisQuantFormat] = QuantFormat.QDQ
    activation_type: Union[QuantType, VitisQuantType] = QuantType.QInt8
    weight_type: Union[QuantFormat, VitisQuantFormat] = QuantType.QInt8

    input_nodes: List[str] = field(default_factory=list)
    output_nodes: List[str] = field(default_factory=list)
    op_types_to_quantize: List[str] = field(default_factory=list)
    nodes_to_quantize: List[str] = field(default_factory=list)
    nodes_to_exclude: List[str] = field(default_factory=list)

    specific_tensor_precision: bool = False
    execution_providers: List[str] = field(default_factory=lambda: ['CPUExecutionProvider'])

    per_channel: bool = False
    reduce_range: bool = False
    optimize_model: bool = False
    use_external_data_format: bool = False

    convert_fp16_to_fp32: bool = False
    convert_nchw_to_nhwc: bool = False

    include_sq: bool = False
    include_cle: bool = False
    include_auto_mp: bool = False
    include_fast_ft: bool = False

    enable_ipu_cnn: bool = False
    enable_ipu_transformer: bool = False

    debug_mode: bool = False
    print_summary: bool = True

    extra_options: Dict[str, Any] = field(default_factory=dict)
