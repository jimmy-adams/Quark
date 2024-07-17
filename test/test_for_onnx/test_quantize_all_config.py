#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import unittest
import torch
import torch.nn as nn
import numpy as np
import onnxruntime
from onnxruntime.quantization import CalibrationDataReader
from quark.onnx import ModelQuantizer
from quark.onnx import get_library_path
from quark.onnx.quantization.config.custom_config import DEFAULT_XINT8_CONFIG, DEFAULT_XINT8_ADAROUND_CONFIG, DEFAULT_XINT8_ADAQUANT_CONFIG, DEFAULT_S8S8_AAWS_CONFIG, DEFAULT_S8S8_AAWS_ADAROUND_CONFIG, DEFAULT_S8S8_AAWS_ADAQUANT_CONFIG, DEFAULT_U8S8_AAWS_CONFIG, DEFAULT_U8S8_AAWS_ADAROUND_CONFIG, DEFAULT_U8S8_AAWS_ADAQUANT_CONFIG, DEFAULT_S16S8_ASWS_CONFIG, DEFAULT_U16S8_AAWS_CONFIG, DEFAULT_U16S8_AAWS_ADAROUND_CONFIG, DEFAULT_U16S8_AAWS_ADAQUANT_CONFIG, DEFAULT_BF16_CONFIG, DEFAULT_BFP16_CONFIG
from quark.onnx.quantization.config.config import Config

input_tensor = np.array([[[[0.26921557, 0.79500909, 0.6102178, 0.04375664],
                           [0.06221361, 0.98258356, 0.38635129, 0.06492238],
                           [0.49631707, 0.35442799, 0.51719146, 0.52100111],
                           [0.04145599, 0.88960236, 0.50627326, 0.57204613]],
                          [[0.99185097, 0.93582153, 0.13174529, 0.42896287],
                           [0.14552133, 0.02538564, 0.0732355, 0.25725371],
                           [0.09856916, 0.43015628, 0.55679755, 0.66560074],
                           [0.9439425, 0.45701841, 0.86791293, 0.64728276]],
                          [[0.29159685, 0.79021383, 0.3117182, 0.11342342],
                           [0.16660495, 0.46426165, 0.31348552, 0.143383],
                           [0.96454802, 0.63258874, 0.30295267, 0.96720039],
                           [0.29879457, 0.79916527, 0.02905061, 0.20115725]]]]).astype(np.float32)

XINT8_golden_output = np.array([[[[0.25390625, 0.16015625, 0.0234375, -0.046875],
                                  [0.1484375, -0.015625, 0.13671875,
                                   0.0390625], [0.125, 0.2734375, 0.421875, 0.11328125],
                                  [0.1484375, 0.13671875, 0.234375, 0.28515625]]]]).astype(np.float32)

XINT8_ADAROUND_golden_output = np.array([[[[0.25, 0.16015625, 0.0234375, -0.05078125],
                                           [0.1484375, -0.01953125, 0.13671875, 0.0390625],
                                           [0.12109375, 0.26953125, 0.421875, 0.11328125],
                                           [0.1484375, 0.13671875, 0.234375, 0.28515625]]]]).astype(np.float32)

XINT8_ADAQUANT_golden_output = np.array([[[[0.25, 0.16015625, 0.0234375, -0.05078125],
                                           [0.14453125, -0.01953125, 0.1328125, 0.0390625],
                                           [0.12109375, 0.265625, 0.41796875, 0.11328125],
                                           [0.1484375, 0.13671875, 0.23046875, 0.28515625]]]]).astype(np.float32)

S8S8_AAWS_golden_output = np.array([[[[0.24136764, 0.1602976, 0.02395251, -0.04790503],
                                      [0.14371508, -0.03500752, 0.13818759, 0.03685002],
                                      [0.12344757, 0.26900515, 0.41456276, 0.11423507],
                                      [0.1510851, 0.13818759, 0.23584014, 0.28558767]]]]).astype(np.float32)

S8S8_AAWS_ADAROUND_golden_output = np.array([[[[0.23952514, 0.1602976, 0.02395251, -0.04790503],
                                               [0.14187258, -0.03685002, 0.13818759, 0.03869252],
                                               [0.12160508, 0.26900515, 0.41272026, 0.11423507],
                                               [0.1492426, 0.13818759, 0.23584014, 0.28558767]]]]).astype(np.float32)

S8S8_AAWS_ADAQUANT_golden_output = np.array([[[[0.24136764, 0.1602976, 0.02395251, -0.04790503],
                                               [0.14187258, -0.03685002, 0.13818759, 0.03869252],
                                               [0.12160508, 0.26900515, 0.41456276, 0.11607757],
                                               [0.1492426, 0.13818759, 0.23584014, 0.28558767]]]]).astype(np.float32)

U8S8_AAWS_golden_output = np.array([[[[0.24136764, 0.1602976, 0.02395251, -0.04790503],
                                      [0.14371508, -0.03500752, 0.13818759, 0.03685002],
                                      [0.12344757, 0.26900515, 0.41456276, 0.11423507],
                                      [0.1510851, 0.13818759, 0.23584014, 0.28558767]]]]).astype(np.float32)

U8S8_AAWS_ADAROUND_golden_output = np.array([[[[0.23952514, 0.1602976, 0.02395251, -0.04790503],
                                               [0.14187258, -0.03685002, 0.13818759, 0.03869252],
                                               [0.12160508, 0.26900515, 0.41272026, 0.11423507],
                                               [0.1492426, 0.13818759, 0.23584014, 0.28558767]]]]).astype(np.float32)

U8S8_AAWS_ADAQUANT_golden_output = np.array([[[[0.24136764, 0.1602976, 0.02395251, -0.04790503],
                                               [0.14187258, -0.03685002, 0.13818759, 0.03869252],
                                               [0.12160508, 0.26900515, 0.41456276, 0.11607757],
                                               [0.1492426, 0.13818759, 0.23584014, 0.28558767]]]]).astype(np.float32)

S16S8_ASWS_golden_output = np.array([[[[0.25221714, 0.16079743, 0.02421408, -0.04817111],
                                       [0.1461713, -0.01723518, 0.1378429, 0.03842893],
                                       [0.12316535, 0.26825705, 0.42113736, 0.11437426],
                                       [0.15020698, 0.13766296, 0.23648572, 0.28625053]]]]).astype(np.float32)

U16S8_AAWS_golden_output = np.array([[[[0.2522219, 0.16079944, 0.02420344, -0.04817029],
                                       [0.14616698, -0.01724208, 0.13784346, 0.03842726],
                                       [0.12316081, 0.26826674, 0.42113698, 0.11437846],
                                       [0.15020327, 0.13765706, 0.23647821, 0.28625444]]]]).astype(np.float32)

U16S8_AAWS_ADAROUND_golden_output = np.array([[[[0.2507164, 0.16078511, 0.0235367, -0.04842839],
                                                [0.14599492, -0.01780845, 0.13730577, 0.03827671],
                                                [0.12124661, 0.26816636, 0.42113698, 0.11468673],
                                                [0.14957239, 0.13645263, 0.23558205, 0.28625444]]]]).astype(np.float32)

U16S8_AAWS_ADAQUANT_golden_output = np.array([[[[0.25057298, 0.15959501, 0.02388799, -0.04870082],
                                                [0.1457655, -0.01739981, 0.13859624, 0.03828388],
                                                [0.12164092, 0.2685105, 0.42113698, 0.1141347],
                                                [0.14882678, 0.13829513, 0.23608391, 0.28570238]]]]).astype(np.float32)

BF16_golden_output = np.array([[[[0.25146484, 0.16027832, 0.0234375, -0.04882812],
                                 [0.1459961, -0.01953125, 0.13647461, 0.03808594],
                                 [0.12158203, 0.26757812, 0.421875, 0.11425781],
                                 [0.14941406, 0.13720703, 0.23535156, 0.2861328]]]]).astype(np.float32)

BFP16_golden_output = np.array([[[[0.25390625, 0.16210938, 0.02612305, -0.04785156],
                                  [0.1484375, -0.0168457, 0.13867188, 0.0390625],
                                  [0.12304688, 0.2734375, 0.421875, 0.11425781],
                                  [0.15039062, 0.13867188, 0.23632812, 0.2890625]]]]).astype(np.float32)


class DataReader(CalibrationDataReader):

    def __init__(self, input_tensor):
        self.data = [input_tensor]
        self.input_name = 'input'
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


class SimpleConvModel(nn.Module):

    def __init__(self):
        super(SimpleConvModel, self).__init__()
        self.conv = nn.Conv2d(in_channels=3, out_channels=1, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        x = self.conv(x)
        return x


def prepare_model():
    torch.manual_seed(42)
    model = SimpleConvModel()

    dummy_input = torch.randn(1, 3, 4, 4)

    onnx_model_path = 'simple_conv_model.onnx'
    torch.onnx.export(model,
                      dummy_input,
                      onnx_model_path,
                      input_names=['input'],
                      output_names=['output'],
                      opset_version=17)

    print(f'Model has been saved to {onnx_model_path}')
    return "simple_conv_model.onnx", "simple_conv_model_quantized.onnx"


def prepare_config(config):
    quant_config = Config(global_quant_config=config)
    return quant_config


def prepare_data():
    data_reader = DataReader(input_tensor)
    return data_reader


def prepare_quantizer(quant_config):
    quantizer = ModelQuantizer(quant_config)
    return quantizer


def quantize_static(quantizer, input_model_path, output_model_path, data_reader):
    quantizer.quantize_model(input_model_path, output_model_path, data_reader)
    print('Quantized the ONNX model and saved it at:', output_model_path)
    return output_model_path


def infer_quantized_model(quantized_model_path):
    sess_options = onnxruntime.SessionOptions()
    sess_options.register_custom_ops_library(get_library_path())
    sess = onnxruntime.InferenceSession(quantized_model_path, sess_options)
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name
    input_data = input_tensor
    output = sess.run([output_name], {input_name: input_data})
    print(f'Model output: {output}')
    return output


def tensor_quantize(config):
    input_model_path, output_model_path = prepare_model()
    data_reader = prepare_data()
    quant_config = prepare_config(config)
    quantizer = prepare_quantizer(quant_config)
    quantized_model_path = quantize_static(quantizer, input_model_path, output_model_path, data_reader)
    output = infer_quantized_model(quantized_model_path)
    return output


class TestTensorQuantize(unittest.TestCase):

    def test_quantize_XINT8(self):
        config = DEFAULT_XINT8_CONFIG
        output = tensor_quantize(config)
        comp_equal = np.allclose(output, XINT8_golden_output, atol=1e-10)
        self.assertEqual(np.all(comp_equal), True)

    def test_quantize_XINT8_ADAROUND(self):
        config = DEFAULT_XINT8_ADAROUND_CONFIG
        output = tensor_quantize(config)
        comp_equal = np.allclose(output, XINT8_ADAROUND_golden_output, atol=1e-10)
        self.assertEqual(np.all(comp_equal), True)

    def test_quantize_XINT8_ADAQUANT(self):
        config = DEFAULT_XINT8_ADAQUANT_CONFIG
        output = tensor_quantize(config)
        comp_equal = np.allclose(output, XINT8_ADAQUANT_golden_output, atol=1e-1)
        self.assertEqual(np.all(comp_equal), True)

    def test_quantize_S8S8_AAWS(self):
        config = DEFAULT_S8S8_AAWS_CONFIG
        output = tensor_quantize(config)
        comp_equal = np.allclose(output, S8S8_AAWS_golden_output, atol=1e-10)
        self.assertEqual(np.all(comp_equal), True)

    def test_quantize_S8S8_AAWS_ADAROUND(self):
        config = DEFAULT_S8S8_AAWS_ADAROUND_CONFIG
        output = tensor_quantize(config)
        comp_equal = np.allclose(output, S8S8_AAWS_ADAROUND_golden_output, atol=1e-10)
        self.assertEqual(np.all(comp_equal), True)

    def test_quantize_S8S8_AAWS_ADAQUANT(self):
        config = DEFAULT_S8S8_AAWS_ADAQUANT_CONFIG
        output = tensor_quantize(config)
        comp_equal = np.allclose(output, S8S8_AAWS_ADAQUANT_golden_output, atol=1e-1)
        self.assertEqual(np.all(comp_equal), True)

    def test_quantize_U8S8_AAWS(self):
        config = DEFAULT_U8S8_AAWS_CONFIG
        output = tensor_quantize(config)
        comp_equal = np.allclose(output, U8S8_AAWS_golden_output, atol=1e-10)
        self.assertEqual(np.all(comp_equal), True)

    def test_quantize_U8S8_AAWS_ADAROUND(self):
        config = DEFAULT_U8S8_AAWS_ADAROUND_CONFIG
        output = tensor_quantize(config)
        comp_equal = np.allclose(output, U8S8_AAWS_ADAROUND_golden_output, atol=1e-10)
        self.assertEqual(np.all(comp_equal), True)

    def test_quantize_U8S8_AAWS_ADAQUANT(self):
        config = DEFAULT_U8S8_AAWS_ADAQUANT_CONFIG
        output = tensor_quantize(config)
        comp_equal = np.allclose(output, U8S8_AAWS_ADAQUANT_golden_output, atol=1e-1)
        self.assertEqual(np.all(comp_equal), True)

    def test_quantize_S16S8_ASWS(self):
        config = DEFAULT_S16S8_ASWS_CONFIG
        output = tensor_quantize(config)
        comp_equal = np.allclose(output, S16S8_ASWS_golden_output, atol=1e-10)
        self.assertEqual(np.all(comp_equal), True)

    def test_quantize_U16S8_AAWS(self):
        config = DEFAULT_U16S8_AAWS_CONFIG
        output = tensor_quantize(config)
        comp_equal = np.allclose(output, U16S8_AAWS_golden_output, atol=1e-10)
        self.assertEqual(np.all(comp_equal), True)

    def test_quantize_U16S8_AAWS_ADAROUND(self):
        config = DEFAULT_U16S8_AAWS_ADAROUND_CONFIG
        output = tensor_quantize(config)
        comp_equal = np.allclose(output, U16S8_AAWS_ADAROUND_golden_output, atol=1e-10)
        self.assertEqual(np.all(comp_equal), True)

    def test_quantize_U16S8_AAWS_ADAQUANT(self):
        config = DEFAULT_U16S8_AAWS_ADAQUANT_CONFIG
        output = tensor_quantize(config)
        comp_equal = np.allclose(output, U16S8_AAWS_ADAQUANT_golden_output, atol=1e-1)
        self.assertEqual(np.all(comp_equal), True)

    def test_quantize_BF16(self):
        config = DEFAULT_BF16_CONFIG
        output = tensor_quantize(config)
        comp_equal = np.allclose(output, BF16_golden_output, atol=1e-10)
        self.assertEqual(np.all(comp_equal), True)

    def test_quantize_BFP16(self):
        config = DEFAULT_BFP16_CONFIG
        output = tensor_quantize(config)
        comp_equal = np.allclose(output, BFP16_golden_output, atol=1e-1)
        self.assertEqual(np.all(comp_equal), True)


if __name__ == '__main__':
    unittest.main()
