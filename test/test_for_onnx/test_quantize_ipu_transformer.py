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
from quark.onnx.quantization.config.custom_config import INT8_TRANSFORMER_DEFAULT_CONFIG, INT8_TRANSFORMER_ACCURATE_CONFIG, INT16_TRANSFORMER_DEFAULT_CONFIG, INT16_TRANSFORMER_ACCURATE_CONFIG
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

INT8_TRANSFORMER_golden_output = np.array([[0.4097347, -0.09403747, 0.06716962, -0.71199805, 0.44331953,
                                            0.14777318, 0.27539545, 0.47018737, 0.6649793, 0.03358481]]).astype(np.float32)

INT8_TRANSFORMER_ACCURATE_golden_output = np.array([[0.36263505, -0.28204948, 0.04700825, -0.75213194, 0.57081443,
                                                     0.08058557, 0.26861855, 0.38278145, 0.7655629, 0.17460206]]).astype(np.float32)

INT16_TRANSFORMER_golden_output = np.array([[0.13535856, 0.6938596, -0.7329068, -0.8139547, 0.2314869,
                                             0.44130704, 0.11938943, 0.8988707, -0.11625311, -0.7321228]]).astype(np.float32)

INT16_TRANSFORMER_ACCURATE_golden_output = np.array([[0.13543288, 0.6938355, -0.73287404, -0.8139299, 0.23148753,
                                                      0.4413654, 0.1193628, 0.89848727, -0.11622717, -0.7321162]]).astype(np.float32)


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


class PatchEmbedding(nn.Module):

    def __init__(self, in_channels, patch_size, emb_size):
        super(PatchEmbedding, self).__init__()
        self.patch_size = patch_size
        self.projection = nn.Conv2d(in_channels, emb_size, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.projection(x)
        x = x.flatten(2)
        x = x.transpose(1, 2)
        return x


class TransformerBlock(nn.Module):

    def __init__(self, emb_size, num_heads, mlp_dim, dropout=0.1):
        super(TransformerBlock, self).__init__()
        self.norm1 = nn.LayerNorm(emb_size)
        self.attn = nn.MultiheadAttention(emb_size, num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(emb_size)
        self.mlp = nn.Sequential(nn.Linear(emb_size, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, emb_size),
                                 nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        x = x + self.mlp(self.norm2(x))
        return x


class ViT(nn.Module):

    def __init__(self, img_size=4, patch_size=2, in_channels=3, emb_size=64, num_heads=4, mlp_dim=128, num_classes=10):
        super(ViT, self).__init__()
        self.patch_embedding = PatchEmbedding(in_channels, patch_size, emb_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, emb_size))
        self.pos_embedding = nn.Parameter(torch.zeros(1, (img_size // patch_size)**2 + 1, emb_size))
        self.transformer = TransformerBlock(emb_size, num_heads, mlp_dim)
        self.mlp_head = nn.Sequential(nn.LayerNorm(emb_size), nn.Linear(emb_size, num_classes))

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embedding(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embedding
        x = self.transformer(x)
        x = self.mlp_head(x[:, 0])
        return x


def prepare_model():
    torch.manual_seed(42)
    model = ViT(img_size=4, patch_size=2, in_channels=3, emb_size=64, num_heads=4, mlp_dim=128, num_classes=10)

    dummy_input = torch.randn(1, 3, 4, 4)

    onnx_model_path = 'vit_model.onnx'
    torch.onnx.export(model,
                      dummy_input,
                      onnx_model_path,
                      input_names=['input'],
                      output_names=['output'],
                      opset_version=17)

    print(f'Model has been saved to {onnx_model_path}')
    return "vit_model.onnx", "vit_quantized.onnx"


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
    sess = onnxruntime.InferenceSession(quantized_model_path)
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name
    input_data = input_tensor
    output = sess.run([output_name], {input_name: input_data})
    print(f'Model output: {output}')
    return output


def tensor_quantize_ipu_transformer(config):
    input_model_path, output_model_path = prepare_model()
    data_reader = prepare_data()
    quant_config = prepare_config(config)
    quantizer = prepare_quantizer(quant_config)
    quantized_model_path = quantize_static(quantizer, input_model_path, output_model_path, data_reader)
    output = infer_quantized_model(quantized_model_path)
    return output


class TestTensorQuantize(unittest.TestCase):

    def test_quantize_INT8_TRANSFORMER(self):
        config = INT8_TRANSFORMER_DEFAULT_CONFIG
        output = tensor_quantize_ipu_transformer(config)
        comp_equal = np.allclose(output, INT8_TRANSFORMER_golden_output, atol=1e-10)
        self.assertEqual(comp_equal, True)

    def test_quantize_INT8_TRANSFORMER_ACCURATE(self):
        config = INT8_TRANSFORMER_ACCURATE_CONFIG
        output = tensor_quantize_ipu_transformer(config)
        comp_equal = np.allclose(output, INT8_TRANSFORMER_ACCURATE_golden_output, atol=1e-10)
        self.assertEqual(comp_equal, True)

    def test_quantize_INT16_TRANSFORMER(self):
        config = INT16_TRANSFORMER_DEFAULT_CONFIG
        output = tensor_quantize_ipu_transformer(config)
        comp_equal = np.allclose(output, INT16_TRANSFORMER_golden_output, atol=1e-10)
        self.assertEqual(comp_equal, True)

    def test_quantize_INT16_TRANSFORMER_ACCURATE(self):
        config = INT16_TRANSFORMER_ACCURATE_CONFIG
        output = tensor_quantize_ipu_transformer(config)
        comp_equal = np.allclose(output, INT16_TRANSFORMER_ACCURATE_golden_output, atol=1e-10)
        self.assertEqual(comp_equal, True)

if __name__ == '__main__':
    unittest.main()
