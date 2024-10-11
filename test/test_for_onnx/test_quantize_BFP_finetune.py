#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import unittest
import torch
import torch.nn as nn
import numpy as np
import onnxruntime
import copy
from onnxruntime.quantization import CalibrationDataReader
from quark.onnx import ModelQuantizer
from quark.onnx.quantization.config.custom_config import BFP16_CONFIG
from quark.onnx.quantization.config.config import Config
from quark.shares.utils.testing_utils import require_torch_gpu
import pytest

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

output_tensor = np.array([[[[0.2421875, 0.1484375, 0.015625, -0.05078125], [0.1328125, -0.03515625, 0.125, 0.03125],
                            [0.109375, 0.25390625, 0.40625, 0.1015625], [0.13671875, 0.12109375, 0.21875,
                                                                         0.2734375]]]]).astype(np.float32)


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


def prepare_config(op_device='cpu', in_device='cpu'):
    config_copy = copy.deepcopy(BFP16_CONFIG)
    config_copy.include_fast_ft = True

    def device_config(device):
        if device == 'cpu':
            true_device = 'cpu'
        elif device == 'cuda':
            true_device = "cuda:0"
        else:
            true_device = 'cpu'
        return true_device
    optim_device = device_config(op_device)
    infer_device = device_config(in_device)
    config_copy.extra_options = {
        'FastFinetune': {
            'LearningRate': 0.1,
            'OptimAlgorithm': 'adaquant',
            'OptimDevice': optim_device,
            'InferDevice': infer_device,
            'DedicateDQNode': True,
        }
    }
    quant_config = Config(global_quant_config=config_copy)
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


def infer_quantized_model(quantized_model_path, device='cpu'):

    so = onnxruntime.SessionOptions()
    from quark.onnx import get_library_path as vai_lib_path
    if device == 'cpu':
        provider = ['CPUExecutionProvider']
    elif device == 'cuda':
        provider = ['CUDAExecutionProvider']
    else:
        provider = ['CPUExecutionProvider']

    providers = onnxruntime.get_available_providers()
    if 'CUDAExecutionProvider' not in providers:
        provider = ['CPUExecutionProvider']
        device = 'cpu'

    so.register_custom_ops_library(vai_lib_path(device))

    sess = onnxruntime.InferenceSession(quantized_model_path, so, providers=provider)
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name
    input_data = input_tensor
    output = sess.run([output_name], {input_name: input_data})
    print(f'Model output: {output}')
    return output


def tensor_quantize(torch_device='cpu', ort_device='cpu'):
    input_model_path, output_model_path = prepare_model()
    data_reader = prepare_data()
    quant_config = prepare_config(torch_device, ort_device)
    quantizer = prepare_quantizer(quant_config)
    quantized_model_path = quantize_static(quantizer, input_model_path, output_model_path, data_reader)
    output = infer_quantized_model(quantized_model_path, ort_device)
    return output


class TestTensorQuantize(unittest.TestCase):

    def test_quantize_BFP_cpu_cpu_fastfinetune(self):
        output = tensor_quantize('cpu', 'cpu')
        comp_equal = np.allclose(output, output_tensor, atol=1e-1)
        self.assertEqual(np.all(comp_equal), True)

    @require_torch_gpu
    @pytest.mark.gpu_test
    def test_quantize_BFP_cuda_cpu_fastfinetune(self):
        output = tensor_quantize('cuda', 'cpu')
        comp_equal = np.allclose(output, output_tensor, atol=1e-1)
        self.assertEqual(np.all(comp_equal), True)

    @pytest.mark.gpu_test
    def test_quantize_BFP_cpu_cuda_fastfinetune(self):
        output = tensor_quantize('cpu', 'cuda')
        comp_equal = np.allclose(output, output_tensor, atol=1e-1)
        self.assertEqual(np.all(comp_equal), True)

    @require_torch_gpu
    @pytest.mark.gpu_test
    def test_quantize_BFP_cuda_cuda_fastfinetune(self):
        output = tensor_quantize('cuda', 'cuda')
        comp_equal = np.allclose(output, output_tensor, atol=1e-1)
        self.assertEqual(np.all(comp_equal), True)


if __name__ == '__main__':
    unittest.main()
