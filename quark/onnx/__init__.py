#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from onnxruntime.quantization.calibrate import (CalibraterBase, CalibrationDataReader, CalibrationMethod,
                                                MinMaxCalibrater)
from onnxruntime.quantization.quant_utils import (QuantizationMode, QuantFormat, QuantType, write_calibration_table)

from quark.onnx.calibration import (Int16Method, PowerOfTwoMethod, LayerWiseMethod, ExtendedCalibrationMethod,
                                    CachedDataReader, RandomDataReader, PathDataReader, create_calibrator_power_of_two,
                                    create_calibrator_float_scale)

from quark.onnx.quantization.quant_utils import ExtendedQuantType, ExtendedQuantFormat, VitisQuantType, VitisQuantFormat
from quark.onnx.quantization.quantize import quantize_static, quantize_dynamic
from quark.onnx.quantization.auto_search import AutoSearch, SearchSpace

from quark.onnx.quantization.api import ModelQuantizer
from quark.onnx.quantization.config.legacy import QuantizationConfig
from quark.onnx.quantization.config.config import QConfig, Config
from quark.onnx.quantization.config.spec import CalibMethod, ScaleType, QuantGranularity, QTensorConfig, Int8Spec, UInt8Spec, XInt8Spec, Int16Spec, UInt16Spec, Int32Spec, UInt32Spec, BFloat16Spec, BFP16Spec, QLayerConfig
from quark.onnx.quantization.config.data_type import DataType, Int4, UInt4, Int8, UInt8, Int16, UInt16, Int32, UInt32, Float16, BFloat16, BFP16
from quark.onnx.quantization.config.algorithm import AlgoConfig, SmoothQuantConfig, CLEConfig, BiasCorrectionConfig, GPTQConfig, AutoMixprecisionConfig, AdaRoundConfig, AdaQuantConfig, QuarotConfig
from quark.onnx.quantization.config.custom_config import XINT8_QCONFIG, XINT8_ADAROUND_QCONFIG, XINT8_ADAQUANT_QCONFIG, A8W8_QCONFIG, A8W8_ADAROUND_QCONFIG, A8W8_ADAQUANT_QCONFIG, A16W8_QCONFIG, A16W8_ADAROUND_QCONFIG, A16W8_ADAQUANT_QCONFIG, BF16_QCONFIG, BFP16_QCONFIG
from quark.onnx.utils.deploy_utils import dump_model

from quark.onnx.operators.custom_ops import (_COP_DOMAIN, _COP_VERSION, get_library_path)


__all__ = [
    "CalibraterBase",
    "CalibrationDataReader",
    "CalibrationMethod",
    "MinMaxCalibrater",
    "QuantizationMode",
    "QuantFormat",
    "QuantType",
    "write_calibration_table",
    "Int16Method",
    "PowerOfTwoMethod",
    "LayerWiseMethod",
    "ExtendedCalibrationMethod",
    "CachedDataReader",
    "RandomDataReader",
    "PathDataReader",
    "create_calibrator_power_of_two",
    "create_calibrator_float_scale",
    "VitisExtendedQuantizer",
    "ExtendedQuantType",
    "ExtendedQuantFormat",
    "VitisQuantType",
    "VitisQuantFormat",
    "quantize_static",
    "quantize_dynamic",
    "AutoSearch",
    "SearchSpace",
    "ModelQuantizer",
    "QConfig",
    "Config",
    "QuantizationConfig",
    "CalibMethod",
    "ScaleType",
    "QuantGranularity",
    "QTensorConfig",
    "Int8Spec",
    "UInt8Spec",
    "XInt8Spec",
    "Int16Spec",
    "UInt16Spec",
    "Int32Spec",
    "UInt32Spec",
    "BFloat16Spec",
    "BFP16Spec",
    "QLayerConfig",
    "DataType",
    "Int4",
    "UInt4",
    "Int8",
    "UInt8",
    "Int16",
    "UInt16",
    "Int32",
    "UInt32",
    "Float16",
    "BFloat16",
    "BFP16",
    "AlgoConfig",
    "SmoothQuantConfig",
    "CLEConfig",
    "BiasCorrectionConfig",
    "GPTQConfig",
    "AutoMixprecisionConfig",
    "AdaRoundConfig",
    "AdaQuantConfig",
    "QuarotConfig",
    "XINT8_QCONFIG",
    "XINT8_ADAROUND_QCONFIG",
    "XINT8_ADAQUANT_QCONFIG",
    "A8W8_QCONFIG",
    "A8W8_ADAROUND_QCONFIG",
    "A8W8_ADAQUANT_QCONFIG",
    "A16W8_QCONFIG",
    "A16W8_ADAROUND_QCONFIG",
    "A16W8_ADAQUANT_QCONFIG",
    "BF16_QCONFIG",
    "BFP16_QCONFIG",
    "dump_model",
    "_COP_DOMAIN",
    "_COP_VERSION",
    "get_library_path",
]
