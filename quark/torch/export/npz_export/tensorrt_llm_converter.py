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

from .config import LAYERNORM_RMS, ModelConfig

MODEL_NAME_TO_HF_ARCH_MAP = {
    "chatglm": "ChatGLMForCausalLM",
    "gptj": "GPTJForCausalLM",
    "llama": "LlamaForCausalLM",
    "mpt": "MPTForCausalLM",
    "gemma": "GemmaForCausalLM",
}

VERSION = "0.1.0"


class TensorRTLLMConverter:

    def __init__(self, model_config: ModelConfig):
        self.model_config = model_config

    def _get_decoder_type(self) -> str:
        return self.model_config.layers[0].decoder_type

    def _get_tensor_parallel_size(self) -> int:
        return self.model_config.tensor_parallel

    def _get_pipeline_parallel_size(self) -> int:
        return self.model_config.pipeline_parallel

    def _create_base_config(self) -> dict:
        base_config = {
            "producer": {
                "name": "quark",
                "version": VERSION,
            },
            "architecture": MODEL_NAME_TO_HF_ARCH_MAP[self._get_decoder_type()],
            "dtype": self.model_config.dtype,
            "num_hidden_layers": len(self.model_config.layers) * self._get_pipeline_parallel_size(),
            "num_attention_heads": self.model_config.num_attention_heads,
            "num_key_value_heads": self.model_config.num_kv_heads,
            "hidden_size": self.model_config.hidden_size,
            "norm_epsilon": self.model_config.layers[0].input_layernorm.eps,
            "vocab_size": self.model_config.vocab_size,
            "max_position_embeddings": self.model_config.max_position_embeddings,
            "hidden_act": self.model_config.hidden_act,
            "use_parallel_embedding": True,
            "embedding_sharding_dim": 0,
            "quantization": {
                "quant_algo": None,
                "kv_cache_quant_algo": None
            },
            "mapping": {
                "world_size": self._get_tensor_parallel_size() * self._get_pipeline_parallel_size(),
                "tp_size": self._get_tensor_parallel_size(),
                "pp_size": self._get_pipeline_parallel_size(),
            },
            "head_size": self.model_config.layers[0].attention_head_size,
            "intermediate_size": self.model_config.layers[0].ffn_hidden_size_local * self._get_tensor_parallel_size(),
        }
        return base_config

    def _update_config_with_quantization(self) -> None:
        if self.model_config.quantization == "fp8":
            self._config["quantization"].update({"quant_algo": "FP8"})
        else:
            self._config["quantization"].update({"quant_algo": self.model_config.quantization})

    def _update_config_with_decoder_type(self) -> None:
        decoder_type = self._get_decoder_type()
        config = self._config

        if decoder_type == "chatglm":
            config.update({
                "position_embedding_type": "rope_gptj",
                "intermediate_size": config["intermediate_size"] // 2,
                "max_position_embeddings": self.model_config.layers[0].seq_length,  # 32768
                "chatglm_version": self.model_config.layers[0].model_name.split("_")[0],
                "add_bias_linear": self.model_config.layers[0].attention.dense.bias is not None,  # False
                "add_qkv_bias": self.model_config.layers[0].attention.qkv.bias is not None,  # True
                "apply_query_key_layer_scaling": False,
                "apply_residual_connection_post_layernorm":
                self.model_config.layers[0].attention.apply_residual_connection_post_layernorm,  # False
                "rmsnorm": self.model_config.layers[0].input_layernorm.layernorm_type == LAYERNORM_RMS,  # True
                "rope_ratio": self.model_config.layers[0].rope_ratio,
            })
        elif decoder_type == "gptj":
            config.update({
                "position_embedding_type": "rope_gptj",
                "rotary_dim": self.model_config.layers[0].attention.rotary_dim,
            })
        elif decoder_type == "llama":
            config.update({
                "position_embedding_type": "rope_gpt_neox",
            })
        elif decoder_type == "gemma":
            config.update({
                "position_embedding_type": "rope_gpt_neox",
            })

    def _update_config_with_kv_cache_dtype(self) -> None:
        if self.model_config.layers[0].attention.kv_cache_dtype is not None:
            self._config["quantization"].update({
                "kv_cache_quant_algo":
                self.model_config.layers[0].attention.kv_cache_dtype,
            })

    def convert(self) -> dict:
        self._config = self._create_base_config()
        self._update_config_with_quantization()
        self._update_config_with_decoder_type()
        self._update_config_with_kv_cache_dtype()
        return self._config
