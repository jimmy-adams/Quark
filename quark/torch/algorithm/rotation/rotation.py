#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import gc
from tqdm import tqdm
from typing import Any, TYPE_CHECKING
import torch
from quark.torch.algorithm.utils.utils import clear_memory
from transformers import PreTrainedModel
from quark.torch.algorithm.processor import BaseAlgoProcessor
from quark.torch.algorithm.rotation.rotation_utils import transform_norm_and_linear, get_rotation_matrix, rotate_in_channels, rotate_out_channels
from quark.torch.algorithm.utils.prepare import get_model_layers

if TYPE_CHECKING:
    from quark.torch.quantization.config.config import RotationConfig

__all__ = ["RotationProcessor"]


class RotationProcessor(BaseAlgoProcessor):

    def __init__(self, model: PreTrainedModel, pre_quant_opt_config: RotationConfig, _data_loader: Any) -> None:
        self.pre_quant_opt_config = pre_quant_opt_config
        self.pre_quant_config_info = self.pre_quant_opt_config.pre_quant_config_info
        assert self.pre_quant_config_info is not None

        self.model = model
        self.backbone = get_model_layers(self.model, self.pre_quant_config_info["backbone"])
        self.layers = get_model_layers(self.model, self.pre_quant_config_info["model_decoder_layers"])

    def apply(self) -> None:
        self.transform_normalize_linear()
        rotation = get_rotation_matrix(self.backbone.config.hidden_size, random=self.pre_quant_opt_config.random)
        self.rotate(rotation)
        clear_memory()

    def transform_normalize_linear(self) -> None:
        prev_modules = get_model_layers(self.model, self.pre_quant_config_info["prev_layer"])
        prev_out_channels_dims = int(self.pre_quant_config_info["prev_out_channels_dims"])
        for layer in tqdm(self.layers,
                          desc="Rotation: Transforming norm and linear",
                          total=self.model.config.num_hidden_layers):
            transform_norm_and_linear(
                parent=layer,
                norm_name=self.pre_quant_config_info["attn_ln_name"],
                next_modules=[
                    get_model_layers(layer, layer_name) for layer_name in self.pre_quant_config_info["proj_qkv"]
                ],
                prev_modules=prev_modules,
                prev_out_channels_dims=prev_out_channels_dims,
            )
            prev_modules = get_model_layers(layer, self.pre_quant_config_info["o_proj"])
            prev_out_channels_dims = 0
            transform_norm_and_linear(
                parent=layer,
                norm_name=self.pre_quant_config_info["ffn_ln_name"],
                next_modules=[
                    get_model_layers(layer, layer_name) for layer_name in self.pre_quant_config_info["proj_1st"]
                ],
                prev_modules=prev_modules,
                prev_out_channels_dims=prev_out_channels_dims,
            )
            prev_modules = get_model_layers(layer, self.pre_quant_config_info["proj_2nd"])
            prev_out_channels_dims = 0
            gc.collect()
            torch.cuda.empty_cache()
        transform_norm_and_linear(
            parent=self.backbone,
            norm_name=self.pre_quant_config_info["final_ln_name"],
            next_modules=[get_model_layers(self.model, self.pre_quant_config_info["final_fc"])],
            prev_modules=prev_modules,
            prev_out_channels_dims=prev_out_channels_dims,
        )

    def rotate(self, rotation: torch.Tensor) -> None:
        # Rotate embeddings
        weight = self.backbone.embed_tokens.weight
        rotation = rotation.to(weight.device)
        rotate_in_channels(weight, rotation=rotation)

        proj_out, proj_2nd = [], []
        # Rotate decoder layers
        for layer in tqdm(self.layers,
                          desc="Rotation: Rotating decoder layers",
                          total=self.model.config.num_hidden_layers):
            layer_proj_qkv = [
                get_model_layers(layer, layer_name) for layer_name in self.pre_quant_config_info["proj_qkv"]
            ]
            layer_proj_o = get_model_layers(layer, self.pre_quant_config_info["o_proj"])
            layer_proj_1st = [
                get_model_layers(layer, layer_name) for layer_name in self.pre_quant_config_info["proj_1st"]
            ]
            layer_proj_2nd = [get_model_layers(layer, self.pre_quant_config_info["proj_2nd"])]
            for proj in layer_proj_qkv:
                rotation = rotation.to(proj.weight.device)
                rotate_in_channels(proj.weight, rotation=rotation)
            rotation = rotation.to(layer_proj_o.weight.device)
            rotate_out_channels(layer_proj_o.weight, rotation=rotation, bias=layer_proj_o.bias)
            proj_out.append(layer_proj_o)
            for fc in layer_proj_1st:
                rotation = rotation.to(fc.weight.device)
                rotate_in_channels(fc.weight, rotation=rotation)
            for fc in layer_proj_2nd:
                rotation = rotation.to(fc.weight.device)
                rotate_out_channels(fc.weight, rotation=rotation, bias=fc.bias)
            proj_2nd.extend(layer_proj_2nd)
            gc.collect()
            torch.cuda.empty_cache()

        weight = get_model_layers(self.model, self.pre_quant_config_info["final_fc"]).weight
        rotation = rotation.to(weight.device)
        rotate_in_channels(weight, rotation=rotation)
