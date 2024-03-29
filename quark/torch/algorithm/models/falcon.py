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

from typing import List, Union, Dict, Any, cast

import torch
import torch.nn as nn
from transformers.models.falcon.modeling_falcon import \
    FalconDecoderLayer as OldFalconDecoderLayer
from transformers.models.falcon.modeling_falcon import FalconForCausalLM

from .base import BaseQuantModelForCausalLM


class FalconForCausalLMConfig(BaseQuantModelForCausalLM):
    # layer_type = "LlamaDecoderLayer"
    # max_new_tokens_key = "max_position_embeddings"
    inside_layer_modules = [["self_attention.query_key_value"],
                            ["self_attention.dense"], ["mlp.dense_h_to_4h"],
                            ["mlp.dense_4h_to_h"]]

    @staticmethod
    def get_model_layers(model: FalconForCausalLM) -> nn.ModuleList:
        return cast(nn.ModuleList, model.transformer.h)

    @staticmethod
    def move_embed(model: FalconForCausalLM,
                   device: Union[str, torch.device]) -> None:
        model.transformer.word_embeddings = model.transformer.word_embeddings.to(
            device)

    @staticmethod
    def get_layers_for_scaling(
            module: OldFalconDecoderLayer, input_feat: Dict[str, Any],
            module_kwargs: Dict[str, Any]) -> List[Dict[str, Any]]:
        layers: List[Dict[str, Any]] = []

        # Falcon 7B (older architecture)
        if module.config.num_attention_heads == 71:
            # linear 1 + attention
            layers.append(
                dict(
                    prev_op=module.input_layernorm,
                    layers=[
                        module.mlp.dense_h_to_4h,
                        module.self_attention.query_key_value
                    ],
                    inp=input_feat['self_attention.query_key_value'],
                    module2inspect=module,
                    kwargs=module_kwargs,
                ))

        # Falcon 40B (newer architecture)
        else:
            # linear 1 + attention
            layers.append(
                dict(
                    prev_op=module.ln_attn,
                    layers=[module.self_attention.query_key_value],
                    inp=input_feat['self_attention.query_key_value'],
                    module2inspect=module,
                    kwargs=module_kwargs,
                ))

            # linear 2
            layers.append(
                dict(
                    prev_op=module.ln_mlp,
                    layers=[module.mlp.dense_h_to_4h],
                    inp=input_feat['mlp.dense_h_to_4h'],
                    module2inspect=module,
                    kwargs=module_kwargs,
                ))

        return layers
