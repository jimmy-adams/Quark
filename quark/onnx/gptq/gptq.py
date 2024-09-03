#
# Copyright(c) 2024 Advanced Micro Devices,Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import os
import torch
import math
import numpy as np
from tqdm.auto import tqdm

import onnx
import onnxruntime
from onnxruntime.transformers.onnx_model import OnnxModel

from typing import Any, Dict, List, Tuple, Union
from collections import OrderedDict
from onnx import ModelProto, NodeProto, TensorProto
from numpy.typing import NDArray


class GPTQ():

    def __init__(self, weight: NDArray[np.float32], extra_options: Dict[str, Any]) -> None:
        self.W = weight
        self.rows: int = self.W.shape[0]
        self.columns: int = self.W.shape[1]
        self.H = np.zeros((self.columns, self.columns))
        self.scale: NDArray[Any] = np.zeros(1)
        self.zero: NDArray[Any] = np.zeros(1)
        self.maxq: NDArray[Any] = np.array(0)
        self.nsamples: int = 0
        self.extra_options = extra_options

    def add_batch(self, inp: NDArray[np.float32]) -> None:
        if len(inp.shape) == 2:
            inp = np.expand_dims(inp, axis=0)
        tmp = inp.shape[0]
        if len(inp.shape) == 4:
            inp = np.reshape(inp, (inp.shape[0], inp.shape[1], -1))
        if len(inp.shape) == 3:
            inp = inp.reshape((-1, inp.shape[-1]))
        inp = np.transpose(inp)
        self.H *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = math.sqrt(2 / self.nsamples) * inp.astype(np.float32)
        self.H += np.dot(inp, np.transpose(inp))

    def fasterquant(
        self,
        blocksize: int = 128,
        percdamp: float = .01,
        groupsize: int = -1,
        actorder: bool = False,
        is_pertensor: bool = False,
    ) -> Tuple[NDArray[np.int8], NDArray[np.float64], NDArray[np.float64]]:

        blocksize = self.extra_options.get('GPTQ_Params', {}).get('BlockSize', 128)
        percdamp = self.extra_options.get('GPTQ_Params', {}).get('PercDamp', 0.01)
        groupsize = self.extra_options.get('GPTQ_Params', {}).get('GroupSize', -1)
        actorder = self.extra_options.get('GPTQ_Params', {}).get('ActOrder', False)
        is_pertensor = self.extra_options.get('GPTQ_Params', {}).get('IsPertensor', False)

        W = self.W.astype(np.float32)

        if not self.ready():
            self.find_params(W, weight=True)

        H = self.H
        del self.H
        dead = np.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0

        scale_list: List[Any] = []
        quant_weights_list = []
        group_quant_weights_list = []
        zero_point_list = []

        Losses = np.zeros_like(W)
        Q = np.zeros_like(W)

        damp = percdamp * np.mean(np.diag(H))
        diag = np.arange(self.columns)

        H[diag, diag] += damp
        H = np.linalg.cholesky(H)
        H = np.linalg.inv(H)
        H = np.linalg.cholesky(H.T @ H).T
        Hinv = H

        num = 0
        for i1 in range(0, self.columns, blocksize):
            i2 = min(i1 + blocksize, self.columns)
            count = i2 - i1

            W1 = W[:, i1:i2].copy()
            Q1 = np.zeros_like(W1)
            Err1 = np.zeros_like(W1)
            Losses1 = np.zeros_like(W1)
            Hinv1 = Hinv[i1:i2, i1:i2]

            for i in range(count):
                w = W1[:, i]
                d = Hinv1[i, i]

                if groupsize != -1:
                    if (i1 + i) % groupsize == 0:
                        self.find_params(W[:, (i1 + i):(i1 + i + groupsize)], weight=True)
                        if is_pertensor:
                            scale_array: Union[List[NDArray[Any]], NDArray[Any]] = np.full((groupsize, 1),
                                                                                           self.scale[0][0])
                            zero_array = np.full((groupsize, 1), self.zero[0][0])
                            scale_list.append(scale_array)
                            zero_point_list.append(zero_array)

                q_int = self.quantize_int(np.expand_dims(w, axis=1), self.scale, self.zero, self.maxq).flatten()
                q = self.quantize_real(np.expand_dims(w, axis=1), self.scale, self.zero, self.maxq).flatten()
                num = num + 1
                if groupsize != -1:
                    group_quant_weights_list.append(q_int)
                    if (num) % groupsize == 0:
                        quant_weights_list.append(group_quant_weights_list)
                        group_quant_weights_list = []
                Q1[:, i] = q_int
                Losses1[:, i] = (w - q)**2 / d**2

                err1 = (w - q) / d
                W1[:, i:] -= np.matmul(np.expand_dims(err1, axis=1), Hinv1[i, i:].reshape(1, -1))
                Err1[:, i] = err1

            Q[:, i1:i2] = Q1
            Losses[:, i1:i2] = Losses1 / 2

            W[:, i2:] -= np.matmul(Err1, Hinv[i1:i2, i2:])

        torch.cuda.synchronize()

        # TODO: support actorder in GPTQ
        # if actorder:
        #     Q = Q[:, invperm]
        W = Q.reshape(self.W.shape).astype(np.int8)
        return W, self.scale, self.zero

    def configure(
        self,
        bits: int,
        perchannel: bool = False,
        sym: bool = False,
        mse: bool = False,
        norm: float = 2.4,
        grid: int = 100,
        maxshrink: float = .8,
        trits: bool = False,
    ) -> None:
        self.maxq = np.array(2**bits - 1)
        self.perchannel = perchannel
        self.sym = sym
        self.mse = self.extra_options.get('GPTQ_Params', {}).get('MSE', False)
        self.norm = norm
        self.grid = grid
        self.maxshrink = maxshrink
        # if trits:
        #     self.maxq = np.array(-1)

    def find_params(self, x: NDArray[np.float32], weight: bool = False) -> None:
        self.maxq = self.maxq
        shape = x.shape
        if self.perchannel:
            if weight:
                x = x
        else:
            x = x.flatten().reshape(1, -1)

        tmp = np.zeros(x.shape[0], dtype=np.float16)
        xmin = np.minimum(np.min(x, axis=1), tmp).astype(np.float16)
        xmax = np.maximum(np.max(x, axis=1), tmp).astype(np.float16)

        if self.sym:
            xmax = np.maximum(np.abs(xmin), xmax)
            tmp = xmin < 0  # type: ignore
            if np.any(tmp):
                xmin[tmp] = -xmax[tmp]
        tmp = (xmin == 0) & (xmax == 0)
        xmin[tmp] = -1
        xmax[tmp] = +1

        if self.maxq < 0:
            self.scale = xmax
            self.zero = xmin
        else:
            if self.perchannel:
                self.scale = (xmax - xmin) / (self.maxq - 1).astype(np.float16)
            else:
                self.scale = (xmax - xmin) / (self.maxq - 1).astype(np.float16)
            if self.sym:
                self.zero = np.full_like(self.scale, 0)
            else:
                self.zero = np.round(0 - xmin / self.scale)

        if self.mse:
            best = np.full([x.shape[0]], float('inf'))
            for i in range(int(self.maxshrink * self.grid)):
                p = 1 - i / self.grid
                xmin1 = p * xmin
                xmax1 = p * xmax
                scale1 = (xmax1 - xmin1) / self.maxq
                zero1 = np.round(-xmin1 / scale1) if not self.sym else self.zero
                q = self.quantize_real(x, np.expand_dims(scale1, axis=1), np.expand_dims(zero1, axis=1), self.maxq)
                q -= x
                np.abs(q)
                np.power(q, self.norm)
                err = np.sum(q, 1)
                tmp = err < best
                if np.any(tmp):
                    best[tmp] = err[tmp]
                    self.scale[tmp] = scale1[tmp]
                    self.zero[tmp] = zero1[tmp]
        if not self.perchannel:
            if weight:
                tmp = shape[0]
            self.scale = self.scale.repeat(tmp)
            self.zero = self.zero.repeat(tmp)
        if weight:
            shape = tuple([-1] + [1] * (len(shape) - 1))
            self.scale = self.scale.reshape(shape)
            self.zero = self.zero.reshape(shape)
            return

    def ready(self) -> bool:
        return bool(np.all(self.scale != 0))

    def quantize_int(self, x: NDArray[np.float32], scale: NDArray[np.float64], zero: NDArray[np.float64],
                     maxq: NDArray[np.float32]) -> Any:
        if maxq < 0:
            return ((x > scale / 2.0) * scale + (x < zero / 2.0) * zero)
        if zero[0][0] == 0:
            q = np.clip(np.around(x / scale) + zero, -127, 127).astype(np.int8)
        else:
            q = np.clip(np.round(x / scale) + zero, 0, maxq).astype(np.uint8)
        return q

    def quantize_real(self, x: NDArray[np.float32], scale: NDArray[np.float64], zero: NDArray[np.float64],
                      maxq: NDArray[np.float32]) -> Any:
        if maxq < 0:
            return ((x > scale / 2.0) * scale + (x < zero / 2.0) * zero)
        if zero[0][0] == 0:
            q = np.clip(np.round(x / scale) + zero, -127, 127).astype(np.int8)
        else:
            q = np.clip(np.round(x / scale) + zero, 0, maxq).astype(np.uint8)
        return scale * (q - zero)


class GptqProcessor():

    def __init__(
            self,
            model_path: str,
            float_model_path: str,
            quantized_model_path: str,
            dataloader: torch.utils.data.DataLoader,  # type: ignore
            extra_options: Dict[str, Any],
            is_large: bool = True,
            providers: List[str] = ["CPUExecutionProvider"]) -> None:
        self.float_model = onnx.load(float_model_path)
        self.onnx_model_float = OnnxModel(self.float_model)
        self.onnx_model_quant = OnnxModel(onnx.load(quantized_model_path))

        self.bits = 8
        self.damp_percent = 0.01
        self.block_size = 128
        self.group_size = -1
        self.act_order = False
        self.static_groups = False

        self.quant_node_list: List[NodeProto] = []
        self.ln_outputs: List[str] = []
        self.out_dict: Dict[str, TensorProto] = {}
        self.extend_output_nodes: List[str] = []
        self.dataloader = dataloader
        self.base_dir = os.path.dirname(model_path)
        self.gptq_model_path = os.path.join(self.base_dir, "decoder_model_gptq.onnx")
        self.tmp_model_path = os.path.join(self.base_dir, "decoder_model_tmp.onnx")
        self.is_large = is_large
        self.providers = providers
        self.extra_options = extra_options

    def init_gptq_quant(self) -> None:
        matmul_node_list = self.onnx_model_float.get_nodes_by_op_type("MatMul")
        gemm_node_list = self.onnx_model_float.get_nodes_by_op_type("Gemm")
        node_list = matmul_node_list + gemm_node_list
        self.quant_node_list = []
        initializer_names = {init.name for init in self.onnx_model_float.model.graph.initializer}

        # determine whether matmul op has weight
        for node in node_list:
            if node.input[1] in initializer_names:
                self.quant_node_list.append(node)
        for node in self.quant_node_list:
            if node.input[0] not in self.ln_outputs:
                self.ln_outputs.append(node.input[0])
                self.float_model.graph.output.extend([onnx.ValueInfoProto(name=node.input[0])])
                self.extend_output_nodes.append(node.input[0])

        sess_options = onnxruntime.SessionOptions()
        sess_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        if self.is_large:
            self.onnx_model_float.save_model_to_file(self.tmp_model_path,
                                                     use_external_data_format=True,
                                                     all_tensors_to_one_file=True)
            session = onnxruntime.InferenceSession(self.tmp_model_path, sess_options, providers=self.providers)
        else:
            session = onnxruntime.InferenceSession(self.float_model.SerializeToString(),
                                                   sess_options,
                                                   providers=self.providers)

        for inputs in tqdm(self.dataloader):
            inputs_dict = inputs
            ort_outs = session.run(self.ln_outputs, inputs_dict)
            self.out_dict = OrderedDict(zip(self.ln_outputs, ort_outs))
            break

    def remove_extend_output_node(self) -> None:
        for node in self.extend_output_nodes:
            if onnx.ValueInfoProto(name=node) in self.float_model.graph.output:
                self.float_model.graph.output.remove(onnx.ValueInfoProto(name=node))

    def get_gptq_model(self) -> ModelProto:
        model = OnnxModel(onnx.load(self.gptq_model_path))
        return self.onnx_model_float.model  # type:ignore

    def apply(self) -> ModelProto:
        # pre-processing
        self.init_gptq_quant()

        for node in self.quant_node_list:
            out_dict_emd = self.out_dict[node.input[0]]
            weight_init = self.onnx_model_float.get_initializer(node.input[1])
            weight_data = onnx.numpy_helper.to_array(weight_init, self.base_dir)
            quantized_per_channel_data_list = []

            # GPTQ process
            if node.op_type == 'MatMul':
                weight_data = np.transpose(weight_data)
            gptq = GPTQ(weight_data, self.extra_options)
            gptq.configure(bits=8, perchannel=False, sym=True, mse=False, trits=False)
            gptq.add_batch(out_dict_emd)
            quantized_weights, scale, zero = gptq.fasterquant(is_pertensor=True)
            quantized_per_channel_data_list.append(quantized_weights)
            quantized_weights = np.concatenate(quantized_per_channel_data_list, axis=1)
            if node.op_type == 'MatMul':
                quantized_weights = np.transpose(quantized_weights)
            scale = scale[0][0].astype(np.float32)
            zero = zero[0][0].astype(np.uint8)

            quantized_weights_init = onnx.numpy_helper.from_array(quantized_weights, weight_init.name + '_quantized')
            weight_init_quant = self.onnx_model_quant.get_initializer(node.input[1] + '_quantized')
            if weight_init_quant is not None:
                self.onnx_model_quant.model.graph.initializer.remove(weight_init_quant)
                self.onnx_model_quant.model.graph.initializer.append(quantized_weights_init)

            scale_init = onnx.numpy_helper.from_array(scale, weight_init.name + '_scale')
            scale_init_quant = self.onnx_model_quant.get_initializer(node.input[1] + '_scale')
            if scale_init_quant is not None:
                self.onnx_model_quant.model.graph.initializer.remove(scale_init_quant)
                self.onnx_model_quant.model.graph.initializer.append(scale_init)

            zero_init = onnx.numpy_helper.from_array(zero, weight_init.name + '_zero_point')
            zero_init_quant = self.onnx_model_quant.get_initializer(node.input[1] + '_zero_point')
            if zero_init_quant is not None:
                self.onnx_model_quant.model.graph.initializer.remove(zero_init_quant)
                self.onnx_model_quant.model.graph.initializer.append(zero_init)

        self.remove_extend_output_node()
        self.onnx_model_quant.save_model_to_file(self.gptq_model_path,
                                                 use_external_data_format=self.is_large,
                                                 all_tensors_to_one_file=True)

        return self.get_gptq_model()
