import dataclasses
from typing import Dict, Union, Any, get_origin, get_args

import math

import numpy as np
import torch

from .config import (
    QUANTIZATION_FP8,
    QUANTIZATION_INT4_AWQ,
    QUANTIZATION_INT8_SQ,
    QUANTIZATION_W4A8_AWQ,
    DecoderLayerConfig,
    LayernormConfig,
    LinearConfig,
    ModelConfig,
    QKVConfig,
)

# numpy doesn't know bfloat16, define abstract binary type instead
np_bfloat16 = np.dtype("V2", metadata={"dtype": "bfloat16"})


class ModelConfigUtils:

    @staticmethod
    def numpy_to_torch(x: np.ndarray) -> torch.Tensor:
        """Convert numpy array to torch tensor."""
        if isinstance(x, torch.Tensor):
            return x
        return torch.tensor(x) if x.dtype != np_bfloat16 else torch.tensor(
            x.view(np.int16)).view(torch.bfloat16)

    @staticmethod
    def model_config_to_dict(model_config: ModelConfig) -> dict:
        """Converts the instance to a python dict."""
        assert model_config is not None, "model_config is None"
        return dataclasses.asdict(model_config)

    @staticmethod
    def split_config_and_weights(config: dict,
                                 weights: Dict[str, torch.Tensor],
                                 prefix: str = "transformer") -> None:
        """Util function to split the weights or any torch.Tensor in nested config to weights."""
        if isinstance(config, dict):
            for k, v in config.items():
                if k == "lm_head":
                    # lm_head is not part of the transformer.
                    array_key = k
                else:
                    array_key = f"{prefix}.{k}"
                if isinstance(v, torch.Tensor):
                    weights[array_key] = v
                    config[k] = f"{array_key}"
                else:
                    ModelConfigUtils.split_config_and_weights(
                        v, weights, array_key)
        elif isinstance(config, list):
            for i, v in enumerate(config):
                array_key = f"{prefix}.{i}"
                if isinstance(v, torch.Tensor):
                    weights[array_key] = v
                    config[i] = f"{array_key}"
                else:
                    ModelConfigUtils.split_config_and_weights(
                        v, weights, array_key)

    @staticmethod
    def unified_weights_key(k: str) -> str:
        """Try to unify the weights dict key between old npz and the new safetensors format."""
        prefixes = ["transformer.", "_np:."]
        for prefix in prefixes:
            if k.startswith(prefix):
                k = k[len(prefix):]
        k = k.replace("final_layernorm", "ln_f")
        return k.replace(":", ".")

    @staticmethod
    def restore_model_config(
            model_config: dict,
            weights: Dict[str, Union[np.ndarray, torch.Tensor]]) -> None:
        """Recursively restores the model_config from json and loads np.ndarray or torch.Tensor weights from weights."""
        unified_key_weights = {
            ModelConfigUtils.unified_weights_key(k): v
            for k, v in weights.items()
        }
        ModelConfigUtils._restore_model_config(model_config,
                                               unified_key_weights)

    @staticmethod
    def _restore_model_config(model_config: Any, weights: Dict[str,
                                                               Any]) -> None:

        def is_tensor_key(k: str) -> bool:
            return isinstance(
                k, str) and ModelConfigUtils.unified_weights_key(k) in weights

        if isinstance(model_config, dict):
            for k, v in model_config.items():
                if is_tensor_key(v):
                    model_config[k] = ModelConfigUtils.numpy_to_torch(
                        weights[ModelConfigUtils.unified_weights_key(v)])
                else:
                    ModelConfigUtils._restore_model_config(v, weights)
        elif isinstance(model_config, list):
            for i, v in enumerate(model_config):
                if is_tensor_key(v):
                    model_config[i] = ModelConfigUtils.numpy_to_torch(
                        weights[ModelConfigUtils.unified_weights_key(v)])
                else:
                    ModelConfigUtils._restore_model_config(v, weights)

    @staticmethod
    def from_dict(class_type: type, data: dict) -> Any:
        """Load the data as a class_type, which must be a dataclass."""
        if data is None:
            return None

        if get_origin(class_type) == Union:
            # Handle QKV
            if all([key in data for key in ["q", "k", "v"]]):
                # splitted qkv case
                class_type = QKVConfig
            else:
                # merged qkv case
                class_type = LinearConfig

        if dataclasses.is_dataclass(class_type):
            fieldtypes = {
                f.name: f.type
                for f in dataclasses.fields(class_type)
            }
            fields_map = {}
            for k, v in data.items():
                if k in fieldtypes:
                    # We only handle keys available in the fields.
                    # Deprecated fields in the checkpoint will be ignored.
                    fields_map[k] = ModelConfigUtils.from_dict(
                        fieldtypes[k], v)
            return class_type(**fields_map)
        elif get_origin(class_type) == list and dataclasses.is_dataclass(
                get_args(class_type)[0]):
            list_value = []
            for child in data:
                child_class_type = get_args(class_type)[0]
                list_value.append(
                    ModelConfigUtils.from_dict(child_class_type, child))
            return list_value
        else:
            return data

    @staticmethod
    def model_config_from_dict(data: dict) -> ModelConfig:
        """Load a dict to a `ModelConfig` instance."""
        config_type = ModelConfig

        config_type_map = {}
        for t in [
                ModelConfig, DecoderLayerConfig, LayernormConfig, LinearConfig
        ]:
            config_type_map[t.__name__] = t

        if "__name__" in data:
            config_name = data.pop("__name__")
            try:
                config_type = config_type_map[config_name]
            except Exception as e:
                raise NotImplementedError(
                    f"{config_name} not supported") from e

        return ModelConfigUtils.from_dict(config_type, data)

    @staticmethod
    def pad_weights(weights: torch.Tensor, tp_size: int) -> torch.Tensor:
        """Pad the weights to the specified tensor parallel size."""
        assert len(weights.shape) > 1

        def _pad_size(original_size, tp_size):
            return int(math.ceil(original_size / tp_size) * tp_size)

        original_size = weights.shape[0]
        padded_size = _pad_size(original_size, tp_size)

        if original_size != padded_size:
            pad_width = padded_size - original_size
            return torch.nn.functional.pad(weights, (0, 0, 0, pad_width),
                                           "constant",
                                           value=0)
        return weights

    @staticmethod
    def merge_qkv(model_config: ModelConfig) -> None:
        """Merge the qkv fields in model_config from QKVConfig to a single LinearConfig."""
        for decoder_config in model_config.layers:
            if isinstance(decoder_config.attention.qkv, QKVConfig):
                splitted_qkv = decoder_config.attention.qkv
                decoder_config.attention.qkv = LinearConfig()
                decoder_config.attention.qkv.weight = splitted_qkv.weight
                decoder_config.attention.qkv.bias = splitted_qkv.bias
                decoder_config.attention.qkv.activation_scaling_factor = (
                    splitted_qkv.activation_scaling_factor)
                decoder_config.attention.qkv.weights_scaling_factor = (
                    splitted_qkv.weights_scaling_factor)

    @staticmethod
    def to_quantized_weight(weight: torch.Tensor,
                            weights_scaling_factor: torch.Tensor,
                            quantization: str) -> torch.Tensor:
        """Converts the weight to the quantized (packed) format based on the specified quantization scheme."""
        # Convert the weight tensor to CPU to avoid potential GPU OOM.
        weight = weight.cpu()
        weights_scaling_factor = weights_scaling_factor.cpu()

        # Apply different quantization schemes based on the `quantization` argument.
        if quantization == QUANTIZATION_FP8:
            # Safe tensors do not support fp8 yet, so we pack the tensors as int8.
            quantized_weight = (weight / weights_scaling_factor).to(
                torch.float8_e4m3fn).view(torch.int8)
        elif quantization == QUANTIZATION_INT8_SQ:
            # Apply int8 symmetric quantization.
            quantized_weight = (weight / weights_scaling_factor).round().clamp(
                -128, 127).to(torch.int8)
        elif quantization in [QUANTIZATION_INT4_AWQ, QUANTIZATION_W4A8_AWQ]:
            # Apply asymmetric quantization with int4x2 format.
            out_dim = weight.size(0)
            in_dim = weight.size(1)
            #import ipdb; ipdb.set_trace()
            # if out_dim == 11008:
            #     import ipdb; ipdb.set_trace()
            if weights_scaling_factor.dim() == 1:
                weights_scaling_factor = weights_scaling_factor.unsqueeze(1)
                weights_scaling_factor = weights_scaling_factor.repeat(1, 2)
            block_size = in_dim // weights_scaling_factor.size(1)
            int8_tensor = ((weight /
                            weights_scaling_factor[:,
                                                   torch.arange(in_dim) //
                                                   block_size]).round().clamp(
                                                       -8, 7).to(torch.int8))
            int8_tensor = int8_tensor.T.reshape(in_dim, out_dim // 2, 2)
            int4x2_tensor = (int8_tensor[:, :, 0]
                             & 0x0F) | (int8_tensor[:, :, 1] << 4)
            quantized_weight = int4x2_tensor.T.contiguous()
        else:
            raise NotImplementedError(
                f"Quantization format {quantization} not supported")

        return quantized_weight

    @staticmethod
    def pack_linear_weights(model_config: ModelConfig) -> None:
        """Pack the quantized linear weights in the model_config to the quantized format."""
        if not model_config.quantization:
            return
        for layer_config in model_config.layers:
            for param_config in [
                    layer_config.attention.qkv, layer_config.attention.dense,
                    layer_config.mlp.fc, layer_config.mlp.gate,
                    layer_config.mlp.proj
            ]:
                if isinstance(
                        param_config, LinearConfig
                ) and param_config.weights_scaling_factor is not None:
                    param_config.weight = ModelConfigUtils.to_quantized_weight(
                        param_config.weight,
                        param_config.weights_scaling_factor,
                        model_config.quantization)
