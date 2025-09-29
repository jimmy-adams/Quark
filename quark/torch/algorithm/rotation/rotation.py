#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Sequence, Set

import torch
import torch.nn as nn
from tqdm import tqdm

from quark.torch.algorithm.processor import BaseAlgoProcessor
from quark.torch.algorithm.rotation.hadamard import _get_hadamard_K, matmul_hadU
from quark.torch.algorithm.rotation.rotation_utils import (
    InputRotationWrapper,
    add_qk_rotation_after_function_call_in_forward,
    get_rotation_matrix,
    rotate_in_channels_,
    rotate_out_channels_,
    transform_norm_and_linear,
)
from quark.torch.algorithm.utils.prepare import get_model_layers
from quark.torch.algorithm.utils.utils import clear_memory
from quark.torch.utils import getattr_recursive
from quark.torch.utils.accelerate_helper import untie_parameters

if TYPE_CHECKING:
    from quark.torch.quantization.config.config import RotationConfig

__all__ = ["RotationProcessor"]


class RotationProcessor(BaseAlgoProcessor):
    def __init__(self, model: nn.Module, rotation_config: RotationConfig, _data_loader: Any) -> None:
        self.model = model
        self.rotation_config = rotation_config

        self.layers = get_model_layers(self.model, rotation_config.model_decoder_layers)

        self.scaling_modules = rotation_config.scaling_layers
        self.rotation_size = rotation_config.rotation_size
        self.random_r1 = rotation_config.random_r1
        self.random_r2 = rotation_config.random_r2
        self.optimized_rotation_path = rotation_config.optimized_rotation_path
        self.online_r1_rotation = rotation_config.online_r1_rotation

        if self.rotation_config.r1:
            self.scaling_layers = RotationProcessor.get_scaling_layers(
                self.layers, rotation_config.scaling_layers, skip_last=self.online_r1_rotation
            )
            assert self.scaling_layers is not None
        else:
            self.scaling_layers = None  # type: ignore

        self.rotation_buffer = {}  # type: ignore

    def apply(self) -> None:
        # R1 needs to be applied on embed_tokens as:
        # W_e' = W_e @ R1
        # R1^(-1) needs to be applied on lm_head as:
        # W_lm' = R1^(-1) @ W_lm.
        # With tied weights we have W_e = W_lm in memory,
        # and end up with `R1^(-1) @ W_e @ R1` which is wrong.
        self.model = untie_parameters(self.model)

        # R1 can be disabled. In Quarot/SpinQuant, it is always offline (can be fully fused into other layers).
        if self.rotation_config.r1:
            self.r1()

        # R2 can be disabled. In Quarot/SpinQuant, it is always offline (can be fully fused into other layers).
        if self.rotation_config.r2:
            self.r2()

        # R3 is useful only in case KV cache is quantized. It is online (can not be fully fused into other layers).
        if self.rotation_config.r3:
            self.r3()

        # R4 is online, can not be fully fused into other layers.
        if self.rotation_config.r4:
            self.r4()

    def get_prev_out_channels_dims(self, prev_modules: list[nn.Module]) -> list[int]:
        prev_out_channels_dims = []
        for module in prev_modules:
            if isinstance(module, nn.Embedding):
                prev_out_channels_dims.append(1)
            elif isinstance(module, nn.Linear):
                prev_out_channels_dims.append(0)
            else:
                raise ValueError("prev_modules is wrong")
        return prev_out_channels_dims

    @classmethod
    def get_scaling_layers(
        cls, layers: nn.ModuleList, scaling_modules: dict[str, list[dict[str, Any]]], skip_last: bool = False
    ) -> list[dict[str, Sequence[str]]]:
        """
        Get the layers where R1 rotation is applied, and preceding normalization layer (used to fuse its weight), preceding layers into which the activation rotation may be merged.

        The argument `skip_last` is used e.g. in case of online R1 rotation, where rotation is not applied on the last layer (lm_head).
        """
        scaling_layers = []
        for i in range(len(layers)):
            scaling_layers_cur = []

            if i == 0:
                for layers_pattern in scaling_modules["first_layer"]:
                    scaling_layers_cur.append(
                        {
                            "prev_modules": [
                                layer_name.replace("layer_id", str(i)) for layer_name in layers_pattern["prev_modules"]
                            ],
                            "norm_module": layers_pattern["norm_module"].replace("layer_id", str(i)),
                            "next_modules": [
                                layer_name.replace("layer_id", str(i)) for layer_name in layers_pattern["next_modules"]
                            ],
                        }
                    )
            else:
                for layers_pattern in scaling_modules["middle_layers"]:
                    scaling_layers_cur.append(
                        {
                            "prev_modules": [
                                layer_name.replace("pre_layer_id", str(i - 1)).replace("layer_id", str(i))
                                for layer_name in layers_pattern["prev_modules"]
                            ],
                            "norm_module": layers_pattern["norm_module"].replace("layer_id", str(i)),
                            "next_modules": [
                                layer_name.replace("layer_id", str(i)) for layer_name in layers_pattern["next_modules"]
                            ],
                        }
                    )
                if i == len(layers) - 1 and not skip_last:
                    for layers_pattern in scaling_modules["last_layer"]:
                        scaling_layers_cur.append(
                            {
                                "prev_modules": [
                                    layer_name.replace("layer_id", str(i))
                                    for layer_name in layers_pattern["prev_modules"]
                                ],
                                "norm_module": layers_pattern["norm_module"].replace("layer_id", str(i)),
                                "next_modules": [
                                    layer_name.replace("layer_id", str(i))
                                    for layer_name in layers_pattern["next_modules"]
                                ],
                            }
                        )
            scaling_layers.extend(scaling_layers_cur)
        return scaling_layers

    def r1(self) -> None:
        if self.rotation_size is not None:
            r1_rotation_size = self.rotation_size
        else:
            r1_rotation_size = self.model.config.hidden_size

        if self.optimized_rotation_path is None:
            r1_rotation = get_rotation_matrix(r1_rotation_size, random=self.random_r1)
        else:
            # TODO: deprecate / remove?
            r1_rotation = torch.load(self.optimized_rotation_path)["R1"]

        for layers_pattern in tqdm(self.scaling_layers, desc="R1 Rotation"):
            next_modules = [getattr_recursive(self.model, layer_name) for layer_name in layers_pattern["next_modules"]]

            prev_modules = [getattr_recursive(self.model, layer_name) for layer_name in layers_pattern["prev_modules"]]

            if not self.online_r1_rotation:
                self.apply_and_fuse_r1(
                    r1_rotation=r1_rotation,
                    layers_pattern=layers_pattern,
                    prev_modules=prev_modules,
                    next_modules=next_modules,
                )
            else:
                self.apply_online_r1(layers_pattern, next_modules, rotation_size=r1_rotation_size)

        clear_memory()

    def apply_and_fuse_r1(
        self,
        r1_rotation: torch.Tensor,
        layers_pattern: dict[str, Any],
        prev_modules: list[nn.Module],
        next_modules: list[nn.Module],
    ) -> None:
        norm_module = getattr_recursive(self.model, layers_pattern["norm_module"])

        rotated_list = []

        prev_out_channels_dims = self.get_prev_out_channels_dims(prev_modules)

        transform_norm_and_linear(
            prev_modules=prev_modules,
            norm_module=norm_module,
            next_modules=next_modules,
            prev_out_channels_dims=prev_out_channels_dims,
        )

        for index in range(len(prev_out_channels_dims)):
            prev_module = prev_modules[index]
            if prev_module in rotated_list:
                continue

            if prev_out_channels_dims[index] == 0:
                rotate_fn = rotate_out_channels_
            else:
                rotate_fn = rotate_in_channels_

            rotate_fn(prev_module, rotation=r1_rotation)

            rotated_list.append(prev_module)

        for i, fc in enumerate(next_modules):
            if fc not in rotated_list:
                rotate_in_channels_(fc, rotation=r1_rotation)
                rotated_list.append(fc)

    def apply_online_r1(
        self, layers_pattern: dict[str, Any], next_modules: list[nn.Module], rotation_size: int
    ) -> None:
        next_modules_parents = []
        for full_layer_name in layers_pattern["next_modules"]:
            # e.g. `"model.layers.10.mlp"`.
            next_module_parent_name = ".".join(full_layer_name.split(".")[:-1])

            if next_module_parent_name == "":
                next_module_parent = self.model
            else:
                next_module_parent = getattr_recursive(self.model, next_module_parent_name)
            relative_layer_name = full_layer_name.split(".")[-1]

            next_modules_parents.append((next_module_parent, relative_layer_name))

        for i, layer in enumerate(next_modules):
            dtype = layer.weight.data.dtype
            in_features = layer.weight.shape[-1]

            # The buffer `rotation_buffer` avoids recomputing the same hadamard matrices multiple times.
            if in_features not in self.rotation_buffer:
                hadamard_K, K = _get_hadamard_K(rotation_size)
                hadamard_K = hadamard_K.to(layer.weight.device)
                self.rotation_buffer[in_features] = (hadamard_K, K)
            else:
                hadamard_K, K = self.rotation_buffer[in_features]

            if rotation_size == layer.weight.data.shape[1]:
                layer.weight.data = matmul_hadU(layer.weight.data, inverse=True, hadamard_K=hadamard_K, K=K).to(dtype)
            else:
                # TODO: cleanup
                assert hadamard_K.shape[0] == rotation_size
                rotate_in_channels_(layer, rotation=hadamard_K.to(torch.float64) / math.sqrt(rotation_size))

            layer_with_input_rotation = InputRotationWrapper(
                layer, hadamard_K=hadamard_K, K=K, rotation_size=rotation_size
            )
            parent_layer, layer_name = next_modules_parents[i]

            setattr(parent_layer, layer_name, layer_with_input_rotation)

    def r2(self) -> None:
        if self.rotation_size is not None:
            r2_rotation_size = self.rotation_size
        else:
            r2_rotation_size = self.model.config.hidden_size // self.model.config.num_attention_heads

        if self.optimized_rotation_path is None:
            rotation2 = get_rotation_matrix(r2_rotation_size, random=self.random_r2)
        else:
            rotations2 = torch.load(self.optimized_rotation_path)

        for idx, layer in tqdm(enumerate(self.layers), desc="R2 Rotation", total=self.model.config.num_hidden_layers):
            layer_proj_v = get_model_layers(layer, self.rotation_config.v_proj)
            layer_proj_o = get_model_layers(layer, self.rotation_config.o_proj)

            if self.optimized_rotation_path is not None:
                rotation2 = rotations2[f"model.layers.{idx}.self_attn.R2"]

            rotation2 = rotation2.to(layer_proj_v.weight.device)
            rotate_out_channels_(layer_proj_v, rotation=rotation2)

            rotation2 = rotation2.to(layer_proj_o.weight.device)
            rotate_in_channels_(layer_proj_o, rotation=rotation2)

            clear_memory()

    def r3(self) -> None:
        if self.rotation_size is not None:
            raise NotImplementedError("R3 does not support custom rotation size at the moment. Please open an issue.")

        for layer in tqdm(self.layers, desc="R3 Rotation"):
            add_qk_rotation_after_function_call_in_forward(
                get_model_layers(layer, self.rotation_config.self_attn),
                "apply_rotary_pos_emb",  # this is the name of the function called in Llama that actually does RoPE
            )
            clear_memory()

    def r4(self) -> None:
        if self.rotation_size is not None:
            custom_rotation_size = True
        else:
            custom_rotation_size = False

        for layer in tqdm(self.layers, desc="R4 Rotation"):
            mlp = get_model_layers(layer, self.rotation_config.mlp)
            dtype = mlp.down_proj.weight.dtype

            if custom_rotation_size:
                rotation4 = get_rotation_matrix(self.rotation_size, random=False)  # type: ignore[arg-type]

                rotate_in_channels_(mlp.down_proj, rotation=rotation4)
            else:
                # `inverse=True` is not required here as nn.Linear already transpose the weight.
                mlp.down_proj.weight.data = matmul_hadU(mlp.down_proj.weight.data).to(dtype)

            mlp.down_proj = InputRotationWrapper(mlp.down_proj, self.rotation_size)
            clear_memory()

    def get_online_rotation_layers(rotation_config: RotationConfig, model: nn.Module) -> set[str]:
        """
        Get the submodule names that are using online rotations.
        """
        layers_online_rotation = set()  # type: ignore

        online_r1_rotation = rotation_config.online_r1_rotation

        scaling_layers = rotation_config.scaling_layers

        if rotation_config.r1 and online_r1_rotation:
            layers = get_model_layers(model, rotation_config.model_decoder_layers)

            scaling_layers = RotationProcessor.get_scaling_layers(layers, scaling_layers, skip_last=True)  # type: ignore

            for scaling_dict in scaling_layers:
                layers_online_rotation = layers_online_rotation.union(set(scaling_dict["next_modules"]))

        # TODO: avoid llama specialization.
        # R4 is always online.
        if rotation_config.r4:
            for name, _ in model.named_modules():
                if "down_proj" in name:
                    layers_online_rotation.add(name)

        return layers_online_rotation
