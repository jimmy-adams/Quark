import math
from typing import List

import torch
import torch.nn as nn

from . import QUANTIZATION_INT4_AWQ, QUANTIZATION_W4A8_AWQ
from .utils import get_rank, get_world_size
from .layer_builder import (
    build_decoder_config,
    build_embedding_config,
    build_layernorm_config,
    build_linear_config,
    check_model_compatibility,
    get_transformer_layers,
    is_decoder_list,
    is_embedding,
    is_layernorm,
    is_linear,
)
from .config import CURRENT_VERSION, ModelConfig
from .config_utils import ModelConfigUtils
from .utils import (
    pad_embedding_lm_head, )


class ConfigConverter:

    def __init__(self,
                 model: torch.nn.Module,
                 decoder_type: str,
                 dtype: torch.dtype = torch.float16):
        self.model = model
        self.decoder_type = decoder_type
        self.dtype = dtype
        self._model_config = None
        self.vocab_size = None
        self.model_metadata_config = None

    def _get_model_metadata_config_and_vocab(self):
        # Get model metadata configurations
        if hasattr(self.model, "config"):
            # Huggingface or Megatron models
            self.model_metadata_config = self.model.config.__dict__
            if hasattr(self.model, "vocab_size"):
                # Megatron case
                self.vocab_size = self.model.vocab_size
            else:
                # Huggingface case
                self.vocab_size = self.model.config.vocab_size
        elif hasattr(self.model, "cfg"):
            # MegatronGPTModel
            self.model_metadata_config = dict(self.model.cfg)
            self.vocab_size = self.model.tokenizer.vocab_size
        else:
            raise ValueError(
                "Cannot find valid model metadata config in model")

        training_pipeline_parallel = self.model_metadata_config.get(
            "pipeline_model_parallel_size", 1)
        training_tensor_parallel = get_world_size(
        ) // training_pipeline_parallel
        self.model_metadata_config[
            "training_pipeline_parallel"] = training_pipeline_parallel
        self.model_metadata_config[
            "training_tensor_parallel"] = training_tensor_parallel

        if "make_vocab_size_divisible_by" in self.model_metadata_config:
            # For some nemo models, the vocab_size is pre-padded.
            # We calculate the pre-padded vocab_size with this config: make_vocab_size_divisible_by.
            make_vocab_size_divisible_by = self.model_metadata_config[
                "make_vocab_size_divisible_by"]
            make_vocab_size_divisible_by_with_tp = (
                make_vocab_size_divisible_by * training_tensor_parallel)
            self.vocab_size = int(
                math.ceil(
                    self.vocab_size / make_vocab_size_divisible_by_with_tp) *
                make_vocab_size_divisible_by_with_tp)
            print(
                f"the new vocab_size is updated: {self.vocab_size}, make_vocab_size_divisible_by"
                f" {make_vocab_size_divisible_by}, training_tensor_parallel"
                f" {training_tensor_parallel}.")

    def _build_model_config(self, transformer_layers):
        # Check model compatibility
        if self.model_metadata_config['training_pipeline_parallel'] == 1:
            compatible, has_positional_embedding, has_embedding_layernorm = check_model_compatibility(
                transformer_layers)
        else:
            # For Megatron models with more than one PP,
            # we skip the compatibility check as not all ranks have the full model.
            compatible = len(transformer_layers) > 0
            has_positional_embedding = False
        assert compatible, "The model is not supported"

        # Build model configuration
        config = ModelConfig(
            version=CURRENT_VERSION,
            dtype=str(self.dtype).split(".")[1],
            rank=get_rank(),
            tensor_parallel=get_world_size(),
            vocab_size=self.vocab_size,
        )
        # Build the full model_config dict layer by layer.
        for module in transformer_layers:
            if is_embedding(module):
                if config.vocab_embedding is None:
                    # We assume the first embedding in the list the vocab_embedding.

                    normalization_constant = 1
                    # Normalize vocab embedding for gemma.
                    if self.decoder_type == "gemma":
                        normalization_constant = self.model_metadata_config[
                            "hidden_size"]**0.5

                    config.vocab_embedding = build_embedding_config(
                        module, self.dtype, norm_const=normalization_constant)
                elif has_positional_embedding:
                    config.positional_embedding = build_embedding_config(
                        module, self.dtype)
            elif is_decoder_list(module):
                layers = []
                for layer in module.children():
                    layers.append(
                        build_decoder_config(layer, self.model_metadata_config,
                                             self.decoder_type, self.dtype))
                config.layers = layers
            elif is_layernorm(module):
                if has_embedding_layernorm and config.ln_embed is None:
                    # Assume embedding_layernorm is placed before the final_layernorm.
                    config.ln_embed = build_layernorm_config(
                        module, self.dtype)
                else:
                    config.ln_f = build_layernorm_config(module, self.dtype)
            elif is_linear(module):
                config.lm_head = build_linear_config(module, "column",
                                                     self.dtype)

        # For the training time PP, not all ranks will have the lm_head layer.
        if config.lm_head is None and self.model_metadata_config[
                "training_pipeline_parallel"] == 1:
            # Models that share weights for lm_head and vocab_embedding
            assert self.decoder_type in [
                "mpt",
                "gpt2",
            ], f"lm_head not available for decoder {self.decoder_type}"
            config.share_embedding_table = True

        config.quantization = config.layers[0].quantization
        if config.quantization in [
                QUANTIZATION_INT4_AWQ, QUANTIZATION_W4A8_AWQ
        ]:
            if config.vocab_size % 64 != 0:
                assert self.model_metadata_config[
                    "training_tensor_parallel"] == 1, "We do not support padding for training time TP"
                print(
                    "Padding vocab_embedding and lm_head for AWQ weights export"
                )
                pad_embedding_lm_head(config)

        return config

    def convert(self) -> List[ModelConfig]:
        # Convert model to model configuration
        self._get_model_metadata_config_and_vocab()
        transformer_layers = get_transformer_layers(self.model)
        check_model_compatibility(transformer_layers)
        self._model_config = self._build_model_config(transformer_layers)
        ModelConfigUtils.merge_qkv(self._model_config)
        ModelConfigUtils.pack_linear_weights(self._model_config)

    @property
    def model_config(self):
        return self._model_config
