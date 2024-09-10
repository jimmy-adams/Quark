#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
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

    def forward(self, x):
        x = torch.mean(x, dim=(2, 3), keepdim=True)
        return x


def prepare_model(input_shape):
    torch.manual_seed(42)
    model = CustomModel()
    dummy_input = torch.randn(input_shape)
    onnx_model_path = 'convert_reduce_mean_to_global_avg_pool.onnx'
    quant_onnx_model_path = 'convert_reduce_mean_to_global_avg_pool_quantized.onnx'
    torch.onnx.export(model,
                      dummy_input,
                      onnx_model_path,
                      input_names=['input'],
                      output_names=['output'],
                      keep_initializers_as_inputs=True,
                      do_constant_folding=False,
                      opset_version=15)

    print(f'Model has been saved to {onnx_model_path}')
    return onnx_model_path, quant_onnx_model_path


def prepare_config(config):
    quant_config = Config(global_quant_config=config)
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


def tensor_quantize(input_shape, excpet_op_type):
    input_data = np.random.random(input_shape).astype(np.float32)
    data_reader = prepare_data(input_data)
    input_model_path, output_model_path = prepare_model(input_shape)
    quant_config = prepare_config(XINT8_CONFIG)
    quantizer = prepare_quantizer(quant_config)
    quantized_model_path = quantize_static(quantizer, input_model_path, output_model_path, data_reader)
    model = onnx.load(quantized_model_path)
    has_op_type = excpet_op_type in [node.op_type for node in model.graph.node]
    output = infer_quantized_model(input_data, quantized_model_path)
    return output, has_op_type


class TestTensorQuantize(unittest.TestCase):

    def test_optimize_convert_reduce_mean_to_global_avg_pool(self):
        input_shape = [1, 3, 4, 4]
        output, has_op_type = tensor_quantize(input_shape, 'GlobalAveragePool')
        golden_output = np.array([[[[0.5390625]], [[0.6328125]], [[0.4921875]]]]).astype(np.float32)
        comp_equal = np.allclose(output, golden_output, atol=1e-10)
        self.assertEqual(np.all(comp_equal), True)
        self.assertEqual(has_op_type, True)

if __name__ == "__main__":
    unittest.main()
