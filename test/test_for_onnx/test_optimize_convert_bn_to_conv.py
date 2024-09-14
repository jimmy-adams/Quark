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

golden_output = np.array([[[[-0.0078125, -0.0078125, 0.08203125, 0.08984375],
                            [-0.16015625, -0.1484375, -0.07421875, -0.06640625],
                            [-0.1171875, -0.19140625, -0.16796875, -0.12890625],
                            [-0.0234375, -0.06640625, -0.0859375, -0.015625]],
                           [[-0.15234375, -0.26171875, -0.3984375, -0.3203125],
                            [-0.3203125, -0.125, -0.2109375, -0.29296875],
                            [-0.1484375, -0.3203125, -0.3671875, -0.32421875],
                            [-0.23828125, -0.1796875, -0.37109375, -0.3671875]]]]).astype(np.float32)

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


class Convert_Bn_To_Conv_Model(nn.Module):
    def __init__(self):
        super(Convert_Bn_To_Conv_Model, self).__init__()

        self.conv = nn.Conv2d(3, 2, kernel_size=3, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(2)
        self.conv_transpose1 = nn.ConvTranspose2d(1, 1, kernel_size=3, stride=1, padding=0)
        self.conv_transpose2 = nn.ConvTranspose2d(1, 1, kernel_size=3, stride=1, padding=0)
        self.bn3 = nn.BatchNorm2d(2)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn1(x)
        x1, x2 = torch.split(x, [1, 1], 1)
        x1 = self.conv_transpose1(x1)
        x2 = self.conv_transpose2(x2)
        x = torch.cat([x1, x2], dim=1)
        x = self.bn3(x)
        return x


def prepare_model(input_shape):
    torch.manual_seed(42)
    model = Convert_Bn_To_Conv_Model()
    dummy_input = torch.randn(input_shape)
    onnx_model_path = 'convert_bn_to_conv.onnx'
    quant_onnx_model_path = 'convert_bn_to_conv_quantized.onnx'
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


def prepare_config1(config):
    quant_config = Config(global_quant_config=config)
    return quant_config

def prepare_config(config):
    config_copy = copy.deepcopy(config)
    config_copy.optimize_model = False
    config_copy.extra_options["SimplifyModel"] = False
    config_copy.extra_options["FoldBatchNorm"] = True
    config_copy.extra_options["ConvertBNToConv"] = True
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

    def test_optimize_convert_bn_to_conv(self):
        input_shape = [1, 3, 4, 4]
        input_data = np.random.random(input_shape).astype(np.float32)
        data_reader = prepare_data(input_data)
        input_model_path, output_model_path = prepare_model(input_shape)
        quant_config = prepare_config(XINT8_CONFIG)
        quantizer = prepare_quantizer(quant_config)
        quantized_model_path = quantize_static(quantizer, input_model_path, output_model_path, data_reader)
        output = infer_quantized_model(input_data, quantized_model_path)
        comp_equal = np.allclose(output, golden_output, atol=1e-1)
        self.assertEqual(comp_equal, True)

        has_target_op_type = contains_op_type(quantized_model_path, 'BatchNormalization')
        self.assertEqual(has_target_op_type, False)


if __name__ == "__main__":
    unittest.main()
