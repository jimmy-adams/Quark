#
# Copyright (C) 2023 - 2025 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Sequence

import torch
import torch.nn as nn
from tqdm import tqdm

from quark.torch.algorithm.processor import BaseAlgoProcessor
from quark.torch.algorithm.rotation.hadamard import _get_hadamard_K, matmul_hadU
from quark.torch.algorithm.rotation.rotation_utils import (
    InputRotationWrapperHadamard,
    InputRotationWrapperOrthogonal,
    add_qk_rotation_after_function_call_in_forward,
    get_rotation_matrix,
    rotate_in_channels_,
    rotate_out_channels_,
    rotate_with_size,
    transform_norm_and_linear,
)
from quark.torch.algorithm.utils.prepare import get_model_layers
from quark.torch.algorithm.utils.utils import clear_memory
from quark.torch.quantization.config.type import QuantizationMode
from quark.torch.quantization.nn.modules.quantize_linear import QuantLinear
from quark.torch.utils import getattr_recursive, setattr_recursive
from quark.torch.utils.accelerate_helper import untie_parameters

if TYPE_CHECKING:
    from quark.torch import ModelQuantizer
    from quark.torch.quantization.config.config import QConfig, RotationConfig


__all__ = ["RotationProcessor"]


class OutputRotationWrapper(nn.Module):
    def __init__(
        self,
        original_module: nn.Module,
        rotation_out: nn.Parameter,
        hint_out: str | None = None,
    ) -> None:
        super().__init__()

        self.original_module = original_module
        self.hint_out = hint_out
        self.rotation_out = rotation_out

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        x = self.original_module(*args, **kwargs)

        x = rotate_with_size(x, rotation_matrix=self.rotation_out)

        return x


class RotationLinear(nn.Module):
    def __init__(
        self,
        linear: nn.Linear,
        hint_in: str | None = None,
        hint_out: str | None = None,
        rotation_in: nn.Parameter | None = None,
        rotation_out: nn.Parameter | None = None,
        rotate_activation: bool = False,
    ) -> None:
        """
        Wrapper around a `nn.Linear` handling activation input and weight rotation for training.

        :param torch.nn.Linear linear: The original nn.Linear to wrap rotations around.
        :param Optional[str] hint_in: The class of rotations the input rotation belongs to. Example: ``"r1"``. Defaults to ``None``.
        :param Optional[str] hint_out: The class of rotations the weight rotation on output feature dimension belongs to. Example: ``"r4"``. Defaults to ``None``.
        :param torch.nn.Parameter rotation_in: The optional learnable input rotation. Example: ``"r4"``. Defaults to ``None``.
        :param torch.nn.Parameter rotation_out: The optional learnable weight rotation on its output feature dimension. Example: ``"r4"``. Defaults to ``None``.
        :param bool rotate_activation: Whether activations should be rotated (on top of weight) when using ``rotation_in``. Defaults to ``False``.
        """
        super().__init__()

        # Quantization is applied AFTER.
        assert isinstance(linear, nn.Linear)

        if linear.bias is not None:
            raise NotImplementedError("bias is currently not supported with trainable rotations. Please open an issue.")

        self.linear = linear
        self.rotation_in = rotation_in
        self.rotation_out = rotation_out

        self.hint_in = hint_in
        self.hint_out = hint_out

        self.rotate_activation = rotate_activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # NOTE: self.linear.weight is never modified in the training.
        weight = self.linear.weight

        if self.rotation_in is not None:
            weight = rotate_with_size(weight, rotation_matrix=self.rotation_in)

            if self.rotate_activation:
                x = rotate_with_size(x, rotation_matrix=self.rotation_in)

        if self.rotation_out is not None:
            # Assume the inverse rotation is applied on activations elsewhere.
            weight = rotate_with_size(weight.T, rotation_matrix=self.rotation_out)
            weight = weight.T.contiguous()

        dtype = x.dtype
        device = x.device
        weight = weight.to(device=device, dtype=dtype)

        if isinstance(self.linear, QuantLinear):
            x = self.linear.forward_with_weight(x, weight=weight)
        elif isinstance(self.linear, nn.Linear):
            # Corresponds to lm_head.
            x = torch.nn.functional.linear(x, weight=weight, bias=self.linear.bias)
        else:
            raise ValueError(
                f"Expected self.linear to be a QuantLinear or nn.Linear, got self.linear {self.linear.__class__}"
            )

        return x


class RotationProcessor(BaseAlgoProcessor):
    def __init__(self, model: nn.Module, rotation_config: RotationConfig, _data_loader: Any) -> None:
        self.model = model
        self.rotation_config = rotation_config

        self.layers = get_model_layers(self.model, rotation_config.model_decoder_layers)

        self.scaling_modules = rotation_config.scaling_layers
        self.rotation_size = rotation_config.rotation_size
        self.random_r1 = rotation_config.random_r1
        self.random_r2 = rotation_config.random_r2
        self.online_r1_rotation = rotation_config.online_r1_rotation

        if self.rotation_config.r1:
            self.scaling_layers = RotationProcessor.get_scaling_layers(
                self.layers, rotation_config.scaling_layers, skip_last=self.online_r1_rotation
            )
            assert self.scaling_layers is not None
        else:
            self.scaling_layers = None  # type: ignore

        self.rotation_buffer = {}  # type: ignore

        self.trainable = rotation_config.trainable
        self.shared_parallel = rotation_config.online_config.shared_parallel  # type: ignore[union-attr]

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

        if self.trainable:
            for name, param in self.model.named_parameters():
                if any([substring in name for substring in ["shared_r1_rotation", "rotation_out", "rotation_in"]]):
                    param.requires_grad = True
                else:
                    param.requires_grad = False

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

        device = next(self.model.parameters()).device

        r1_rotation = get_rotation_matrix(r1_rotation_size, random=self.random_r1, device=device)

        if self.trainable and not self.online_r1_rotation:
            r1_rotation = nn.Parameter(r1_rotation)
            self.model.shared_r1_rotation = r1_rotation

        for layers_pattern in tqdm(self.scaling_layers, desc="R1 Rotation"):
            next_modules = [getattr_recursive(self.model, layer_name) for layer_name in layers_pattern["next_modules"]]

            prev_modules = [getattr_recursive(self.model, layer_name) for layer_name in layers_pattern["prev_modules"]]

            if not self.trainable:
                if self.online_r1_rotation:
                    self.apply_online_r1(
                        layers_pattern=layers_pattern, next_modules=next_modules, rotation_size=r1_rotation_size
                    )
                else:
                    self.apply_and_fuse_r1(
                        r1_rotation=r1_rotation,
                        layers_pattern=layers_pattern,
                        prev_modules=prev_modules,
                        next_modules=next_modules,
                    )
            else:
                if self.online_r1_rotation:
                    self.apply_r1_for_online_training(
                        layers_pattern=layers_pattern,
                        next_modules=next_modules,
                        rotation_size=r1_rotation_size,
                    )
                else:
                    self.apply_r1_for_offline_training(
                        r1_rotation=r1_rotation,
                        layers_pattern=layers_pattern,
                        prev_modules=prev_modules,
                        next_modules=next_modules,
                    )

        clear_memory()

    def fuse_normalization(
        self,
        layers_pattern: dict[str, Any],
        prev_modules: list[nn.Module],
        next_modules: list[nn.Module],
    ) -> None:
        """
        Fuse RMSNorm or LayerNorm into the following layers.
        """
        norm_module = getattr_recursive(self.model, layers_pattern["norm_module"])

        prev_out_channels_dims = self.get_prev_out_channels_dims(prev_modules)

        transform_norm_and_linear(
            prev_modules=prev_modules,
            norm_module=norm_module,
            next_modules=next_modules,
            prev_out_channels_dims=prev_out_channels_dims,
        )

    def apply_r1_for_online_training(
        self,
        layers_pattern: dict[str, Any],
        next_modules: list[nn.Module],
        rotation_size: int,
        rotate_activation: bool = True,
    ) -> None:
        if self.shared_parallel:
            r1_rotation = get_rotation_matrix(
                rotation_size, random=self.random_r1, device=next_modules[0].weight.device
            )
            r1_rotation = nn.Parameter(r1_rotation)
        else:
            r1_rotation = None

        for i, layer in enumerate(next_modules):
            full_layer_name = layers_pattern["next_modules"][i]

            # e.g. `"model.layers.10.mlp"`.
            next_module_parent_name = ".".join(full_layer_name.split(".")[:-1])

            if next_module_parent_name == "":
                next_module_parent = self.model
            else:
                next_module_parent = getattr_recursive(self.model, next_module_parent_name)
            relative_layer_name = full_layer_name.split(".")[-1]

            if not self.shared_parallel:
                r1_rotation = get_rotation_matrix(rotation_size, random=self.random_r1, device=layer.weight.device)
                r1_rotation = nn.Parameter(r1_rotation)

            assert not isinstance(layer, RotationLinear)
            rotation_linear = RotationLinear(
                layer, rotation_in=r1_rotation, hint_in="r1", rotate_activation=rotate_activation
            )

            setattr(next_module_parent, relative_layer_name, rotation_linear)

    def apply_r1_for_offline_training(
        self,
        r1_rotation: torch.nn.Parameter,
        layers_pattern: dict[str, Any],
        prev_modules: list[nn.Module],
        next_modules: list[nn.Module],
    ) -> None:
        assert isinstance(r1_rotation, torch.nn.Parameter)

        self.fuse_normalization(layers_pattern=layers_pattern, prev_modules=prev_modules, next_modules=next_modules)

        rotated_list = []
        prev_out_channels_dims = self.get_prev_out_channels_dims(prev_modules)

        for index in range(len(prev_out_channels_dims)):
            full_layer_name = layers_pattern["prev_modules"][index]

            # e.g. `"model.layers.10.mlp"`.
            prev_module_parent_name = ".".join(full_layer_name.split(".")[:-1])

            if prev_module_parent_name == "":
                prev_module_parent = self.model
            else:
                prev_module_parent = getattr_recursive(self.model, prev_module_parent_name)
            relative_layer_name = full_layer_name.split(".")[-1]

            prev_module = prev_modules[index]
            if prev_module in rotated_list:
                continue

            if isinstance(prev_module, nn.Embedding):
                wrapped_embedding = OutputRotationWrapper(prev_module, hint_out="r1", rotation_out=r1_rotation)

                setattr(prev_module_parent, relative_layer_name, wrapped_embedding)
            elif isinstance(prev_module, nn.Linear):
                rotation_linear = RotationLinear(
                    prev_module, rotation_out=r1_rotation, hint_out="r1", rotate_activation=False
                )

                setattr(prev_module_parent, relative_layer_name, rotation_linear)
            else:
                raise ValueError("unsupported!")

            rotated_list.append(prev_module)

        # Apply R1 on `next_modules` weights in the input feature, i.e. QKV projections, gate/up projections, lm_head.
        # We pass `rotate_activation=False` as activation rotations were fused into preceding layers (embed_tokens, o_proj and down_proj).
        for i, layer in enumerate(next_modules):
            full_layer_name = layers_pattern["next_modules"][i]

            # e.g. `"model.layers.10.mlp"`.
            next_module_parent_name = ".".join(full_layer_name.split(".")[:-1])

            if next_module_parent_name == "":
                next_module_parent = self.model
            else:
                next_module_parent = getattr_recursive(self.model, next_module_parent_name)
            relative_layer_name = full_layer_name.split(".")[-1]

            assert not isinstance(layer, RotationLinear)
            rotation_linear = RotationLinear(layer, rotation_in=r1_rotation, hint_in="r1", rotate_activation=False)

            setattr(next_module_parent, relative_layer_name, rotation_linear)

    def fuse_r1(
        self,
        r1_rotation: torch.Tensor,
        prev_modules: list[nn.Module],
        next_modules: list[nn.Module],
    ) -> None:
        """
        Fuse R1 in a decoder layer, assuming RMSNorm/LayerNorm have already been fused.
        """
        rotated_list = []
        prev_out_channels_dims = self.get_prev_out_channels_dims(prev_modules)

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

        for _, fc in enumerate(next_modules):
            if fc not in rotated_list:
                rotate_in_channels_(fc, rotation=r1_rotation)
                rotated_list.append(fc)

    def apply_and_fuse_r1(
        self,
        r1_rotation: torch.Tensor,
        layers_pattern: dict[str, Any],
        prev_modules: list[nn.Module],
        next_modules: list[nn.Module],
    ) -> None:
        self.fuse_normalization(layers_pattern=layers_pattern, prev_modules=prev_modules, next_modules=next_modules)

        self.fuse_r1(r1_rotation=r1_rotation, prev_modules=prev_modules, next_modules=next_modules)

    def apply_online_r1(
        self,
        layers_pattern: dict[str, Any],
        next_modules: list[nn.Module],
        rotation_size: int,
    ) -> None:
        """
        Inserts InputRotationWrapper modules in a decoder layer, running activation rotations online.
        """
        for i, layer in enumerate(next_modules):
            full_layer_name = layers_pattern["next_modules"][i]

            # e.g. `"model.layers.10.mlp"`.
            next_module_parent_name = ".".join(full_layer_name.split(".")[:-1])

            if next_module_parent_name == "":
                next_module_parent = self.model
            else:
                next_module_parent = getattr_recursive(self.model, next_module_parent_name)
            relative_layer_name = full_layer_name.split(".")[-1]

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
                # `inverse=True` is not required here as nn.Linear already transpose the weight.
                layer.weight.data = matmul_hadU(layer.weight.data, hadamard_K=hadamard_K, K=K).to(dtype)
            else:
                assert hadamard_K.shape[0] == rotation_size
                rotate_in_channels_(layer, rotation=hadamard_K.to(torch.float64) / math.sqrt(rotation_size))

            layer_with_input_rotation = InputRotationWrapperHadamard(
                layer, hadamard_K=hadamard_K, K=K, rotation_size=rotation_size
            )

            setattr(next_module_parent, relative_layer_name, layer_with_input_rotation)

    def r2(self) -> None:
        if self.rotation_size is not None:
            r2_rotation_size = self.rotation_size
        else:
            r2_rotation_size = getattr(
                self.model.config, "head_dim", self.model.config.hidden_size // self.model.config.num_attention_heads
            )

        if not self.trainable:
            device = next(self.model.parameters()).device
            rotation2 = get_rotation_matrix(r2_rotation_size, random=self.random_r2, device=device)

        for i, layer in tqdm(enumerate(self.layers), desc="R2 Rotation", total=self.model.config.num_hidden_layers):
            layer_proj_v = get_model_layers(layer, self.rotation_config.v_proj)
            layer_proj_o = get_model_layers(layer, self.rotation_config.o_proj)

            if not self.trainable:
                rotation2 = rotation2.to(layer_proj_v.weight.device)
                rotate_out_channels_(layer_proj_v, rotation=rotation2)

                rotation2 = rotation2.to(layer_proj_o.weight.device)
                rotate_in_channels_(layer_proj_o, rotation=rotation2)

                clear_memory()
            else:
                if isinstance(layer_proj_v, RotationLinear):
                    device = layer_proj_v.linear.weight.device
                else:
                    device = layer_proj_v.weight.device

                rotation2 = get_rotation_matrix(r2_rotation_size, random=self.random_r2, device=device)
                rotation2 = torch.nn.Parameter(rotation2)

                if self.rotation_config.r1:
                    assert isinstance(layer_proj_v, RotationLinear)
                    layer_proj_v.rotation_out = rotation2
                    layer_proj_v.hint_out = "r2"
                else:
                    rotation_linear_v_proj = RotationLinear(
                        layer_proj_v, rotation_out=rotation2, hint_out="r2", rotate_activation=False
                    )

                    setattr_recursive(layer, self.rotation_config.v_proj, rotation_linear_v_proj)

                if self.rotation_config.r1 and not self.online_r1_rotation:
                    assert isinstance(layer_proj_o, RotationLinear)
                    assert layer_proj_o.rotation_in is None

                    layer_proj_o.rotation_in = rotation2
                    layer_proj_o.hint_in = "r2"
                    layer_proj_o.rotate_activation = False
                else:
                    rotation_linear_o_proj = RotationLinear(
                        layer_proj_o, rotation_in=rotation2, hint_in="r2", rotate_activation=False
                    )
                    setattr_recursive(layer, self.rotation_config.o_proj, rotation_linear_o_proj)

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
            r4_rotation_size = self.rotation_size
        else:
            custom_rotation_size = False
            r4_rotation_size = self.model.config.intermediate_size

        for layer in tqdm(self.layers, desc="R4 Rotation"):
            mlp = get_model_layers(layer, self.rotation_config.mlp)

            if not self.trainable:
                dtype = mlp.down_proj.weight.dtype
                device = mlp.down_proj.weight.device

                if custom_rotation_size:
                    rotation4 = get_rotation_matrix(self.rotation_size, random=False, device=device)  # type: ignore[arg-type]

                    rotate_in_channels_(mlp.down_proj, rotation=rotation4)
                else:
                    # `inverse=True` is not required here as nn.Linear already transpose the weight.
                    mlp.down_proj.weight.data = matmul_hadU(mlp.down_proj.weight.data).to(dtype)

                mlp.down_proj = InputRotationWrapperHadamard(mlp.down_proj, self.rotation_size)
            else:
                if isinstance(mlp.down_proj, RotationLinear):
                    device = mlp.down_proj.linear.weight.device
                else:
                    device = mlp.down_proj.weight.device

                rotation4 = get_rotation_matrix(r4_rotation_size, random=False, device=device)
                rotation4 = torch.nn.Parameter(rotation4)

                if isinstance(mlp.down_proj, RotationLinear):
                    assert mlp.down_proj.rotation_in is None
                    mlp.down_proj.rotation_in = rotation4
                    mlp.down_proj.hint_in = "r4"
                    mlp.down_proj.rotate_activation = True
                else:
                    rotation_linear_down_proj = RotationLinear(
                        mlp.down_proj, rotation_in=rotation4, hint_in="r4", rotate_activation=True
                    )

                    # TODO: avoid llama specialization.
                    down_proj_name = f"{self.rotation_config.mlp}.down_proj"

                    setattr_recursive(layer, down_proj_name, rotation_linear_down_proj)

            clear_memory()

    @staticmethod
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

        # R4 is always online.
        if rotation_config.r4:
            for name, _ in model.named_modules():
                if "down_proj" in name:
                    layers_online_rotation.add(name)

        return layers_online_rotation

    @staticmethod
    def post_process_trained_rotation(
        model: nn.Module, quantizer: ModelQuantizer, original_dynamic_input_tensors: bool | None
    ) -> nn.Module:
        """
        This method removes trainable rotations, fuse the weight rotations, and if necessary inserts ``InputRotationWrapperOrthogonal`` for online activation rotation.

        Moreover, this method runs round-to-nearest quantization for weights.
        """
        for name, submodule in model.named_modules():
            if isinstance(submodule, RotationLinear):
                original_linear = submodule.linear

                if submodule.rotation_in is not None:
                    rotate_in_channels_(original_linear, submodule.rotation_in)

                if submodule.rotation_out is not None:
                    rotate_out_channels_(original_linear, submodule.rotation_out)

                if not submodule.rotate_activation:
                    # Offline activation rotation.
                    setattr_recursive(model, name, original_linear)
                else:
                    # Online activation rotation.
                    assert submodule.rotation_in is not None

                    layer_with_input_rotation = InputRotationWrapperOrthogonal(
                        original_linear,
                        rotation_matrix=submodule.rotation_in.data,
                    )

                    setattr_recursive(model, name, layer_with_input_rotation)

        for name, submodule in model.named_modules():
            if isinstance(submodule, OutputRotationWrapper):
                original_module = submodule.original_module

                original_module.weight.data = rotate_with_size(
                    original_module.weight.data,
                    rotation_matrix=submodule.rotation_out.data,
                )

                setattr_recursive(model, name, original_module)

        if hasattr(model, "shared_r1_rotation"):
            delattr(model, "shared_r1_rotation")
            torch.cuda.empty_cache()

        quant_config = quantizer.config

        # Quantize weights if they were quantized.
        if quant_config.global_quant_config.input_tensors is not None:
            assert original_dynamic_input_tensors is not None
            if isinstance(quant_config.global_quant_config.input_tensors, list):
                raise ValueError(
                    f"Trainable rotations are not tested with hierarchical quantization. Got quant_config.global_quant_config.input_tensors={quant_config.global_quant_config.input_tensors}."
                )

            quant_config.global_quant_config.input_tensors.is_dynamic = original_dynamic_input_tensors

        if quant_config.global_quant_config.weight is not None:
            if isinstance(quant_config.global_quant_config.weight, list):
                raise ValueError(
                    f"Trainable rotations are not tested with hierarchical quantization. Got quant_config.global_quant_config.input_tensors={quant_config.global_quant_config.weight}."
                )

            quant_config.global_quant_config.weight.is_dynamic = False

        # Re-init correct values
        quantizer.init_config()

        assert quantizer.is_weight_only or (quantizer.is_act_dynamic and not quantizer.is_act_contain_scale_per_tensor)
        assert quantizer.config.quant_mode is QuantizationMode.eager_mode

        # Quantize weights.
        quantizer._do_calibration(model)

        return model

    @staticmethod
    def get_trainable_parameters(model: nn.Module, rotation_config: RotationConfig) -> list[nn.Parameter]:
        """
        Gets a list of trainable parameters to train orthogonal transforms.

        This function assumes that the model has run through `model = quantizer.quantize_model` already.
        """
        if not rotation_config.trainable:
            raise ValueError(
                "RotationProcessor.get_trainable_parameters was called but rotation_config.trainable is False. Something is likely wrong."
            )
        trainable_parameters = []
        trainable_parameters_pointers = set()

        if hasattr(model, "shared_r1_rotation"):
            trainable_parameters.append(model.shared_r1_rotation)
            trainable_parameters_pointers.add(model.shared_r1_rotation.data_ptr())

        for _, submodule in model.named_modules():
            if isinstance(submodule, RotationLinear):
                if (
                    submodule.rotation_in is not None
                    and submodule.rotation_in.data_ptr() not in trainable_parameters_pointers
                ):
                    trainable_parameters.append(submodule.rotation_in)
                    trainable_parameters_pointers.add(submodule.rotation_in.data_ptr())

                if (
                    submodule.rotation_out is not None
                    and submodule.rotation_out.data_ptr() not in trainable_parameters_pointers
                ):
                    trainable_parameters.append(submodule.rotation_out)
                    trainable_parameters_pointers.add(submodule.rotation_out.data_ptr())

        return trainable_parameters

    @staticmethod
    def prepare_model_for_reloading_fake(model: nn.Module, quantization_config: QConfig) -> None:
        """
        Prepares a model using ``weight_format="fake_quantized"`` to reload online rotations.

        The case ``weight_format="real_quantized"`` is handled directly in ``QParamsLinearWithRotation``.
        """
        rotation_config = quantization_config.get_rotation_config()

        if rotation_config is None:
            raise RuntimeError(
                "rotation_config is None in `prepare_model_for_reloading`, which is unexpected. Please open an issue."
            )

        layers_online_rotation = RotationProcessor.get_online_rotation_layers(rotation_config, model)

        if rotation_config.r3:
            raise NotImplementedError(
                "Reloading a model quantization using rotation algorithm with r3=True is not supported at the moment. Please open an issue."
            )

        for name, module in model.named_modules():
            if isinstance(module, QuantLinear) and name in layers_online_rotation:
                rotation_size = rotation_config.rotation_size  # type: ignore[union-attr]
                trainable = rotation_config.trainable  # type: ignore[union-attr]

                if rotation_size is None:
                    rotation_size = module.in_features

                if trainable:
                    rotation_dtype = torch.float64
                else:
                    rotation_dtype = torch.bool

                input_rotation = torch.zeros(
                    (rotation_size, rotation_size), device=module.weight.device, dtype=rotation_dtype
                )
                module.register_buffer("input_rotation", input_rotation)
