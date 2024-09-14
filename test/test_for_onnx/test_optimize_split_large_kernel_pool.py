#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import copy
import unittest
import torch
import torch.nn as nn
import numpy as np
import onnx
import onnxruntime
from onnxruntime.quantization import CalibrationDataReader
from quark.onnx import ModelQuantizer
from quark.onnx.quantization.config.custom_config import XINT8_CONFIG
from quark.onnx.quantization.config.config import Config

np.random.seed(12345)

golden_output1 = np.array([[[[0.2890625]], [[0.234375]], [[-0.1875]], [[-0.2734375]],
                            [[-0.609375]], [[0.0078125]], [[-0.109375]], [[0.]],
                            [[-0.28125]], [[-0.1484375]], [[-0.3984375]], [[0.3359375]],
                            [[-0.53125]], [[-0.1484375]], [[-0.046875]], [[-0.1875]]]]).astype(np.float32)

golden_output2 = np.array([[[[0.2578125]], [[0.2109375]], [[-0.1875]], [[-0.2890625]],
                            [[-0.578125]], [[0.0078125]], [[-0.09375]], [[0.]],
                            [[-0.2890625]], [[-0.1484375]], [[-0.3828125]], [[0.328125]],
                            [[-0.515625]], [[-0.1328125]], [[-0.0546875]], [[-0.1640625]]]]).astype(np.float32)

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


class CustomModel(nn.Module):
    def __init__(self):
        super(CustomModel, self).__init__()
        self.conv = nn.Conv2d(3, 2, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        x = self.conv(x)
        x1, x2 = torch.split(x, [1, 1], 1)
        x = torch.cat([x1, x2], dim=1)
        return x


class Split_Large_Kernel_Pool_Model(nn.Module):
    def __init__(self):
        super(Split_Large_Kernel_Pool_Model, self).__init__()
        self.conv = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        x = self.conv(x)
        x = self.pool(x)
        return x


def prepare_model(input_shape):
    torch.manual_seed(42)
    model = Split_Large_Kernel_Pool_Model()
    dummy_input = torch.randn(input_shape)
    onnx_model_path = 'split_large_kernel_pool.onnx'
    quant_onnx_model_path = 'split_large_kernel_pool_quantized.onnx'
    torch.onnx.export(model,
                      dummy_input,
                      onnx_model_path,
                      input_names=['input'],
                      output_names=['output'],
                      keep_initializers_as_inputs=True,
                      do_constant_folding=False,
                      opset_version=17)

    print(f'Model has been saved to {onnx_model_path}')
    return onnx_model_path, quant_onnx_model_path


def prepare_config(config):
    config_copy = copy.deepcopy(config)
    quant_config = Config(global_quant_config=config_copy)
    return quant_config


def prepare_data(input_tensor):
    data_reader = DataReader(input_tensor)
    return data_reader


def prepare_quantizer(quant_config):
    quantizer = ModelQuantizer(quant_config)
    return quantizer


def quantize_static(quantizer, input_model_path, output_model_path, data_reader):
    quantizer.quantize_model(input_model_path, output_model_path, data_reader)
    print('Quantized the ONNX model and saved it at:', output_model_path)
    return output_model_path


def infer_quantized_model(input_data, quantized_model_path):
    sess = onnxruntime.InferenceSession(quantized_model_path)
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name
    output = sess.run([output_name], {input_name: input_data})
    print(f'Model output: {output}')
    return output


def contains_op_type(model_path, target_op_type):
    model = onnx.load(model_path)
    return any(node.op_type == target_op_type for node in model.graph.node)


class TestTensorQuantize(unittest.TestCase):

    def test_optimize_split_large_kernel_pool_with_input_shape_23x23(self):
        input_shape = [1, 3, 23, 23]
        input_data = np.random.random(input_shape).astype(np.float32)
        data_reader = prepare_data(input_data)
        input_model_path, output_model_path = prepare_model(input_shape)
        quant_config = prepare_config(XINT8_CONFIG)
        quantizer = prepare_quantizer(quant_config)
        quantized_model_path = quantize_static(quantizer, input_model_path, output_model_path, data_reader)
        output = infer_quantized_model(input_data, quantized_model_path)
        comp_equal = np.allclose(output, golden_output1, atol=1e-1)
        self.assertEqual(comp_equal, True)

        contains_average_pool = contains_op_type(quantized_model_path, 'AveragePool')
        self.assertEqual(contains_average_pool, False)

    def test_optimize_split_large_kernel_pool_with_input_shape_25x25(self):
        input_shape = [1, 3, 25, 25]
        input_data = np.random.random(input_shape).astype(np.float32)
        data_reader = prepare_data(input_data)
        input_model_path, output_model_path = prepare_model(input_shape)
        quant_config = prepare_config(XINT8_CONFIG)
        quantizer = prepare_quantizer(quant_config)
        quantized_model_path = quantize_static(quantizer, input_model_path, output_model_path, data_reader)
        output = infer_quantized_model(input_data, quantized_model_path)
        comp_equal = np.allclose(output, golden_output2, atol=1e-1)
        self.assertEqual(comp_equal, True)

        contains_average_pool = contains_op_type(quantized_model_path, 'AveragePool')
        self.assertEqual(contains_average_pool, True)


if __name__ == "__main__":
    unittest.main()
