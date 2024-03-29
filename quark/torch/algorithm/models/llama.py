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

from typing import Any, Dict, List, Union, cast

import torch
import torch.nn as nn
from transformers.models.llama.modeling_llama import \
    LlamaDecoderLayer as OldLlamaDecoderLayer
from transformers.models.llama.modeling_llama import \
    LlamaForCausalLM as OldLlamaForCausalLM

from .base import BaseQuantModelForCausalLM


class LlamaForCausalLMConfig(BaseQuantModelForCausalLM):
    # layer_type = "LlamaDecoderLayer"
    # max_new_tokens_key = "max_position_embeddings"
    inside_layer_modules = [[
        "self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj"
    ], ["self_attn.o_proj"], ["mlp.up_proj", "mlp.gate_proj"],
                            ["mlp.down_proj"]]

    @staticmethod
    def get_model_layers(model: OldLlamaForCausalLM) -> nn.ModuleList:
        return cast(nn.ModuleList, model.model.layers)

    @staticmethod
    def move_embed(model: OldLlamaForCausalLM,
                   device: Union[str, torch.device]) -> None:
        model.model.embed_tokens = model.model.embed_tokens.to(device)

    @staticmethod
    def get_layers_for_scaling(
            module: OldLlamaDecoderLayer, input_feat: Dict[str, Any],
            module_kwargs: Dict[str, Any]) -> List[Dict[str, Any]]:
        layers: List[Dict[str, Any]] = []

        # attention input
        layers.append(
            dict(
                prev_op=module.input_layernorm,
                layers=[
                    module.self_attn.q_proj, module.self_attn.k_proj,
                    module.self_attn.v_proj
                ],
                inp=input_feat['self_attn.q_proj'],
                module2inspect=module.self_attn,
                kwargs=module_kwargs,
            ))

        # attention out
        # Please refer to https://github.com/mit-han-lab/llm-awq/pull/67#issue-1850622696
        if module.self_attn.v_proj.weight.shape == module.self_attn.o_proj.weight.shape:
            layers.append(
                dict(
                    prev_op=module.self_attn.v_proj,
                    layers=[module.self_attn.o_proj],
                    inp=input_feat['self_attn.o_proj'],
                ))

        # linear 1
        layers.append(
            dict(
                prev_op=module.post_attention_layernorm,
                layers=[module.mlp.gate_proj, module.mlp.up_proj],
                inp=input_feat['mlp.gate_proj'],
                module2inspect=module.mlp,
            ))

        # linear 2
        layers.append(
            dict(
                prev_op=module.mlp.up_proj,
                layers=[module.mlp.down_proj],
                inp=input_feat['mlp.down_proj'],
            ))

        return layers
