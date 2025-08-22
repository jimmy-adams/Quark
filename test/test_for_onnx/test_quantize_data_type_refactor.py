#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import unittest

import numpy as np
import onnxruntime
from onnxruntime.quantization import CalibrationDataReader
from testing_utils import prepare_model

from quark.onnx import ModelQuantizer, get_library_path
from quark.onnx.quantization.config.config import Config
from quark.onnx.quantization.config.custom_config import (
    A8W8_CONFIG,
    A16W8_CONFIG,
    BF16_CONFIG,
    BFP16_CONFIG,
    XINT8_CONFIG,
)
from quark.shares.utils.log import ScreenLogger
from quark.shares.utils.testing_utils import use_temporary_directory

logger = ScreenLogger(__name__)

input_tensor = np.array(
    [
        [
            [
                [0.26921557, 0.79500909, 0.6102178, 0.04375664],
                [0.06221361, 0.98258356, 0.38635129, 0.06492238],
                [0.49631707, 0.35442799, 0.51719146, 0.52100111],
                [0.04145599, 0.88960236, 0.50627326, 0.57204613],
            ],
            [
                [0.99185097, 0.93582153, 0.13174529, 0.42896287],
                [0.14552133, 0.02538564, 0.0732355, 0.25725371],
                [0.09856916, 0.43015628, 0.55679755, 0.66560074],
                [0.9439425, 0.45701841, 0.86791293, 0.64728276],
            ],
            [
                [0.29159685, 0.79021383, 0.3117182, 0.11342342],
                [0.16660495, 0.46426165, 0.31348552, 0.143383],
                [0.96454802, 0.63258874, 0.30295267, 0.96720039],
                [0.29879457, 0.79916527, 0.02905061, 0.20115725],
            ],
        ]
    ]
).astype(np.float32)

XINT8_golden_output = np.array(
    [
        [
            [
                [0.25390625, 0.16015625, 0.0234375, -0.046875],
                [0.1484375, -0.015625, 0.13671875, 0.0390625],
                [0.125, 0.2734375, 0.421875, 0.11328125],
                [0.1484375, 0.13671875, 0.234375, 0.28515625],
            ]
        ]
    ]
).astype(np.float32)

BF16_golden_output = np.array(
    [
        [
            [
                [0.25195312, 0.16113281, 0.02368164, -0.04907227],
                [0.14648438, -0.01916504, 0.13671875, 0.03759766],
                [0.12207031, 0.26757812, 0.421875, 0.11376953],
                [0.14941406, 0.13769531, 0.23535156, 0.28515625],
            ]
        ]
    ]
).astype(np.float32)

BFP16_golden_output = np.array(
    [
        [
            [
                [0.25390625, 0.16210938, 0.02612305, -0.04785156],
                [0.1484375, -0.0168457, 0.13867188, 0.0390625],
                [0.12304688, 0.2734375, 0.421875, 0.11425781],
                [0.15039062, 0.13867188, 0.23632812, 0.2890625],
            ]
        ]
    ]
).astype(np.float32)


A8W8_golden_output = np.array(
    [
        [
            [
                [0.19242026, 0.15924434, 0.02322313, -0.04644627],
                [0.1061629, -0.07298699, 0.13602121, 0.0364935],
                [0.11943326, 0.27204242, 0.37157014, 0.11279808],
                [0.1426564, 0.13602121, 0.23554893, 0.26872483],
            ]
        ]
    ]
).astype(np.float32)

A16W8_golden_output = np.array(
    [
        [
            [
                [0.25223204, 0.1608725, 0.02419967, -0.04816788],
                [0.14623955, -0.01730752, 0.13784297, 0.03843401],
                [0.12315857, 0.2682537, 0.421334, 0.11437622],
                [0.15019996, 0.13766295, 0.23646754, 0.2862556],
            ]
        ]
    ]
).astype(np.float32)


class DataReader(CalibrationDataReader):
    def __init__(self, input_tensor):
        self.data = [input_tensor]
        self.input_name = "input"
        self.index = 0

    def get_next(self):
        if self.index < len(self.data):
            input_dict = {self.input_name: self.data[self.index]}
            self.index += 1
            return input_dict
        else:
            return None

    def rewind(self):
        self.index = 0


def prepare_config(config):
    quant_config = Config(global_quant_config=config)
    return quant_config


def prepare_data():
    data_reader = DataReader(input_tensor)
    return data_reader


def prepare_quantizer(quant_config):
    quantizer = ModelQuantizer(quant_config)
    return quantizer


def quantize_static(quantizer, activation_type, weight_type, input_model_path, output_model_path, data_reader):
    quantizer.quantize_model(input_model_path, output_model_path, data_reader, activation_type, weight_type)
    logger.info(f"Quantized the ONNX model and saved it at: {output_model_path}")
    return output_model_path


def infer_quantized_model(quantized_model_path):
    sess_options = onnxruntime.SessionOptions()
    sess_options.register_custom_ops_library(get_library_path())
    sess = onnxruntime.InferenceSession(quantized_model_path, sess_options)
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name
    input_data = input_tensor
    output = sess.run([output_name], {input_name: input_data})
    logger.info(f"Model output: {output}")
    return output


def tensor_quantize(config, activation_type, weight_type, output_dir):
    input_model_path, output_model_path = prepare_model(output_dir)
    data_reader = prepare_data()
    quant_config = prepare_config(config)
    quantizer = prepare_quantizer(quant_config)
    quantized_model_path = quantize_static(
        quantizer, activation_type, weight_type, input_model_path, output_model_path, data_reader
    )
    output = infer_quantized_model(quantized_model_path)
    return output


class TestTensorQuantize(unittest.TestCase):
    @use_temporary_directory
    def test_quantize_XINT8(self, tmpdir: str):
        from quark.shares.data_type import Int8, UInt8

        config = XINT8_CONFIG
        activation_type = UInt8()
        weight_type = Int8()
        output = tensor_quantize(config, activation_type, weight_type, tmpdir)
        comp_equal = np.allclose(output, XINT8_golden_output, atol=1e-1)
        self.assertEqual(np.all(comp_equal), True)

    @use_temporary_directory
    def test_quantize_A8W8(self, tmpdir: str):
        from quark.shares.data_type import Int8

        config = A8W8_CONFIG
        activation_type = Int8()
        weight_type = Int8()
        output = tensor_quantize(config, activation_type, weight_type, tmpdir)
        comp_equal = np.allclose(output, A8W8_golden_output, atol=1e-1)
        self.assertEqual(np.all(comp_equal), True)

    @use_temporary_directory
    def test_quantize_A16W8(self, tmpdir: str):
        from quark.shares.data_type import Int8, Int16

        config = A16W8_CONFIG
        activation_type = Int16()
        weight_type = Int8()
        output = tensor_quantize(config, activation_type, weight_type, tmpdir)
        comp_equal = np.allclose(output, A16W8_golden_output, atol=1e-1)
        self.assertEqual(np.all(comp_equal), True)

    @use_temporary_directory
    def test_quantize_BF16(self, tmpdir: str):
        from quark.shares.data_type import BFloat16

        config = BF16_CONFIG
        activation_type = BFloat16()
        weight_type = BFloat16()
        output = tensor_quantize(config, activation_type, weight_type, tmpdir)
        comp_equal = np.allclose(output, BF16_golden_output, atol=1e-1)
        self.assertEqual(np.all(comp_equal), True)

    @use_temporary_directory
    def test_quantize_BFP16(self, tmpdir: str):
        from quark.shares.data_type import BFP16

        config = BFP16_CONFIG
        activation_type = BFP16()
        weight_type = BFP16()
        output = tensor_quantize(config, activation_type, weight_type, tmpdir)
        comp_equal = np.allclose(output, BFP16_golden_output, atol=1e-1)
        self.assertEqual(np.all(comp_equal), True)


if __name__ == "__main__":
    unittest.main()
