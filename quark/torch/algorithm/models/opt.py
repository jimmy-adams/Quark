#
# Copyright 2019 Xilinx Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Any, Dict, List, cast

import torch.nn as nn
from transformers.models.opt.modeling_opt import (OPTDecoderLayer,
                                                  OPTForCausalLM)

from .base import BaseQuantModelForCausalLM


class OptForCausalLMConfig(BaseQuantModelForCausalLM):
    # layer_type = "OPTDecoderLayer"
    # max_new_tokens_key = "max_position_embeddings"

    inside_layer_modules = [[
        "self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj"
    ], ["self_attn.out_proj"], ["fc1"], ["fc2"]]

    @staticmethod
    def get_model_layers(model: OPTForCausalLM) -> nn.ModuleList:
        return cast(nn.ModuleList, model.model.decoder.layers)

    @staticmethod
    def move_embed(model: OPTForCausalLM, device: str) -> None:
        model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.to(
            device)
        model.model.decoder.embed_positions = model.model.decoder.embed_positions.to(
            device)

    @staticmethod
    def get_layers_for_scaling(
            module: OPTDecoderLayer, input_feat: Dict[str, Any],
            module_kwargs: Dict[str, Any]) -> List[Dict[str, Any]]:
        layers: List[Dict[str, Any]] = []
        # attention input
        layers.append(
            dict(
                prev_op=module.self_attn_layer_norm,
                layers=[
                    module.self_attn.q_proj, module.self_attn.k_proj,
                    module.self_attn.v_proj
                ],
                inp=input_feat['self_attn.q_proj'],
                module2inspect=module.self_attn,
                kwargs=module_kwargs,
            ))

        # attention out
        layers.append(
            dict(
                prev_op=module.self_attn.v_proj,
                layers=[module.self_attn.out_proj],
                inp=input_feat['self_attn.out_proj'],
            ))

        # linear 1
        layers.append(
            dict(
                prev_op=module.final_layer_norm,
                layers=[module.fc1],
                inp=input_feat['fc1'],
            ))

        # linear 2
        layers.append(
            dict(
                prev_op=module.fc1,
                layers=[module.fc2],
                inp=input_feat['fc2'],
            ))

        return layers
