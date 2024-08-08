#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import copy
from typing import Dict, Any

from quark.onnx.quantization.config.config import QuantizationConfig

from onnxruntime.quantization.calibrate import CalibrationMethod
from onnxruntime.quantization.quant_utils import QuantType, QuantFormat

from quark.onnx.quant_utils import PowerOfTwoMethod, VitisQuantType, VitisQuantFormat

DEFAULT_ADAROUND_PARAMS = {
    'DataSize': 1000,
    'FixedSeed': 1705472343,
    'BatchSize': 2,
    'NumIterations': 1000,
    'LearningRate': 0.1,
    'OptimAlgorithm': 'adaround',
    'OptimDevice': 'cpu',
    'EarlyStop': True,
}

DEFAULT_ADAQUANT_PARAMS = {
    'DataSize': 1000,
    'FixedSeed': 1705472343,
    'BatchSize': 2,
    'NumIterations': 1000,
    'LearningRate': 0.00001,
    'OptimAlgorithm': 'adaquant',
    'OptimDevice': 'cpu',
    'EarlyStop': True,
}

DEFAULT_UINT8_DYNAMIC_QUANT_CONFIG = QuantizationConfig(weight_type=QuantType.QUInt8, use_static_quant=False)

DEFAULT_XINT8_CONFIG = QuantizationConfig(calibrate_method=PowerOfTwoMethod.MinMSE,
                                          activation_type=QuantType.QUInt8,
                                          weight_type=QuantType.QInt8,
                                          enable_npu_cnn=True,
                                          extra_options={'ActivationSymmetric': True})

DEFAULT_XINT8_ADAROUND_CONFIG = QuantizationConfig(calibrate_method=PowerOfTwoMethod.MinMSE,
                                                   activation_type=QuantType.QUInt8,
                                                   weight_type=QuantType.QInt8,
                                                   enable_npu_cnn=True,
                                                   include_fast_ft=True,
                                                   extra_options={
                                                       'ActivationSymmetric': True,
                                                       'FastFinetune': DEFAULT_ADAROUND_PARAMS
                                                   })

DEFAULT_XINT8_ADAQUANT_CONFIG = QuantizationConfig(calibrate_method=PowerOfTwoMethod.MinMSE,
                                                   activation_type=QuantType.QUInt8,
                                                   weight_type=QuantType.QInt8,
                                                   enable_npu_cnn=True,
                                                   include_fast_ft=True,
                                                   extra_options={
                                                       'ActivationSymmetric': True,
                                                       'FastFinetune': DEFAULT_ADAQUANT_PARAMS
                                                   })

DEFAULT_S8S8_AAWS_CONFIG = QuantizationConfig(calibrate_method=CalibrationMethod.Percentile,
                                              quant_format=QuantFormat.QDQ,
                                              activation_type=QuantType.QInt8,
                                              weight_type=QuantType.QInt8,
                                              extra_options={'Percentile': 99.9999})

DEFAULT_S8S8_AAWS_ADAROUND_CONFIG = QuantizationConfig(calibrate_method=CalibrationMethod.Percentile,
                                                       quant_format=QuantFormat.QDQ,
                                                       activation_type=QuantType.QInt8,
                                                       weight_type=QuantType.QInt8,
                                                       include_fast_ft=True,
                                                       extra_options={
                                                           'Percentile': 99.9999,
                                                           'FastFinetune': DEFAULT_ADAROUND_PARAMS
                                                       })

DEFAULT_S8S8_AAWS_ADAQUANT_CONFIG = QuantizationConfig(calibrate_method=CalibrationMethod.Percentile,
                                                       quant_format=QuantFormat.QDQ,
                                                       activation_type=QuantType.QInt8,
                                                       weight_type=QuantType.QInt8,
                                                       include_fast_ft=True,
                                                       extra_options={
                                                           'Percentile': 99.9999,
                                                           'FastFinetune': DEFAULT_ADAQUANT_PARAMS
                                                       })

DEFAULT_U8S8_AAWS_CONFIG = QuantizationConfig(calibrate_method=CalibrationMethod.Percentile,
                                              quant_format=QuantFormat.QDQ,
                                              activation_type=QuantType.QUInt8,
                                              weight_type=QuantType.QInt8)

DEFAULT_U8S8_AAWS_ADAROUND_CONFIG = QuantizationConfig(calibrate_method=CalibrationMethod.Percentile,
                                                       quant_format=QuantFormat.QDQ,
                                                       activation_type=QuantType.QUInt8,
                                                       weight_type=QuantType.QInt8,
                                                       include_fast_ft=True,
                                                       extra_options={'FastFinetune': DEFAULT_ADAROUND_PARAMS})

DEFAULT_U8S8_AAWS_ADAQUANT_CONFIG = QuantizationConfig(calibrate_method=CalibrationMethod.Percentile,
                                                       quant_format=QuantFormat.QDQ,
                                                       activation_type=QuantType.QUInt8,
                                                       weight_type=QuantType.QInt8,
                                                       include_fast_ft=True,
                                                       extra_options={'FastFinetune': DEFAULT_ADAQUANT_PARAMS})

DEFAULT_S16S8_ASWS_CONFIG = QuantizationConfig(calibrate_method=CalibrationMethod.Percentile,
                                               quant_format=VitisQuantFormat.QDQ,
                                               activation_type=VitisQuantType.QInt16,
                                               weight_type=QuantType.QInt8,
                                               extra_options={'ActivationSymmetric': True})

DEFAULT_S16S8_ASWS_ADAROUND_CONFIG = QuantizationConfig(calibrate_method=CalibrationMethod.Percentile,
                                                        quant_format=VitisQuantFormat.QDQ,
                                                        activation_type=VitisQuantType.QInt16,
                                                        weight_type=QuantType.QInt8,
                                                        include_fast_ft=True,
                                                        extra_options={
                                                            'ActivationSymmetric': True,
                                                            'FastFinetune': DEFAULT_ADAROUND_PARAMS
                                                        })

DEFAULT_S16S8_ASWS_ADAQUANT_CONFIG = QuantizationConfig(calibrate_method=CalibrationMethod.Percentile,
                                                        quant_format=VitisQuantFormat.QDQ,
                                                        activation_type=VitisQuantType.QInt16,
                                                        weight_type=QuantType.QInt8,
                                                        include_fast_ft=True,
                                                        extra_options={
                                                            'ActivationSymmetric': True,
                                                            'FastFinetune': DEFAULT_ADAQUANT_PARAMS
                                                        })

DEFAULT_U16S8_AAWS_CONFIG = QuantizationConfig(calibrate_method=CalibrationMethod.Percentile,
                                               quant_format=VitisQuantFormat.QDQ,
                                               activation_type=VitisQuantType.QUInt16,
                                               weight_type=QuantType.QInt8)

DEFAULT_U16S8_AAWS_ADAROUND_CONFIG = QuantizationConfig(calibrate_method=CalibrationMethod.Percentile,
                                                        quant_format=VitisQuantFormat.QDQ,
                                                        activation_type=VitisQuantType.QUInt16,
                                                        weight_type=QuantType.QInt8,
                                                        include_fast_ft=True,
                                                        extra_options={'FastFinetune': DEFAULT_ADAROUND_PARAMS})

DEFAULT_U16S8_AAWS_ADAQUANT_CONFIG = QuantizationConfig(calibrate_method=CalibrationMethod.Percentile,
                                                        quant_format=VitisQuantFormat.QDQ,
                                                        activation_type=VitisQuantType.QUInt16,
                                                        weight_type=QuantType.QInt8,
                                                        include_fast_ft=True,
                                                        extra_options={'FastFinetune': DEFAULT_ADAQUANT_PARAMS})

DEFAULT_BF16_CONFIG = QuantizationConfig(calibrate_method=CalibrationMethod.MinMax,
                                         quant_format=VitisQuantFormat.QDQ,
                                         activation_type=VitisQuantType.QBFloat16,
                                         weight_type=VitisQuantType.QBFloat16)

DEFAULT_BFP16_CONFIG = QuantizationConfig(calibrate_method=CalibrationMethod.MinMax,
                                          quant_format=VitisQuantFormat.BFPFixNeuron)

DEFAULT_S16S16_MIXED_S8S8_CONFIG = QuantizationConfig(calibrate_method=CalibrationMethod.Percentile,
                                                      quant_format=VitisQuantFormat.QDQ,
                                                      activation_type=VitisQuantType.QInt16,
                                                      weight_type=VitisQuantType.QInt16,
                                                      include_auto_mp=True,
                                                      extra_options={
                                                          'Percentile': 99.9999,
                                                          'Int32Bias': False,
                                                          'AutoMixprecision': {
                                                              'ActTargetQuantType': QuantType.QInt8,
                                                              'WeightTargetQuantType': QuantType.QInt8,
                                                              'OutputIndex': 0,
                                                          }
                                                      })

DEFAULT_INT8_TRANSFORMER_CONFIG = QuantizationConfig(calibrate_method=CalibrationMethod.MinMax,
                                                     quant_format=QuantFormat.QDQ,
                                                     activation_type=QuantType.QInt8,
                                                     weight_type=QuantType.QInt8,
                                                     enable_npu_transformer=True)

DefaultConfigMapping = {
    'UINT8_DYNAMIC_QUANT': DEFAULT_UINT8_DYNAMIC_QUANT_CONFIG,
    'XINT8': DEFAULT_XINT8_CONFIG,
    'XINT8_ADAROUND': DEFAULT_XINT8_ADAROUND_CONFIG,
    'XINT8_ADAQUANT': DEFAULT_XINT8_ADAQUANT_CONFIG,
    'S8S8_AAWS': DEFAULT_S8S8_AAWS_CONFIG,
    'S8S8_AAWS_ADAROUND': DEFAULT_S8S8_AAWS_ADAROUND_CONFIG,
    'S8S8_AAWS_ADAQUANT': DEFAULT_S8S8_AAWS_ADAQUANT_CONFIG,
    'U8S8_AAWS': DEFAULT_U8S8_AAWS_CONFIG,
    'U8S8_AAWS_ADAROUND': DEFAULT_U8S8_AAWS_ADAROUND_CONFIG,
    'U8S8_AAWS_ADAQUANT': DEFAULT_U8S8_AAWS_ADAQUANT_CONFIG,
    'S16S8_ASWS': DEFAULT_S16S8_ASWS_CONFIG,
    'S16S8_ASWS_ADAROUND': DEFAULT_S16S8_ASWS_ADAROUND_CONFIG,
    'S16S8_ASWS_ADAQUANT': DEFAULT_S16S8_ASWS_ADAQUANT_CONFIG,
    'U16S8_AAWS': DEFAULT_U16S8_AAWS_CONFIG,
    'U16S8_AAWS_ADAROUND': DEFAULT_U16S8_AAWS_ADAROUND_CONFIG,
    'U16S8_AAWS_ADAQUANT': DEFAULT_U16S8_AAWS_ADAQUANT_CONFIG,
    'BF16': DEFAULT_BF16_CONFIG,
    'BFP16': DEFAULT_BFP16_CONFIG,
    'S16S16_MIXED_S8S8': DEFAULT_S16S16_MIXED_S8S8_CONFIG,
    'INT8_TRANSFORMER': DEFAULT_INT8_TRANSFORMER_CONFIG,
}


def get_default_config_mapping() -> Dict[str, QuantizationConfig]:
    return DefaultConfigMapping


def get_default_config(config_name: str) -> Any:
    if config_name not in DefaultConfigMapping:
        raise ValueError("Unexpected config name: {}".format(config_name))

    return copy.deepcopy(DefaultConfigMapping[config_name])
