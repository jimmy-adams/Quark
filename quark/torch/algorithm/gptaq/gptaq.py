#
# Modifications copyright(c) 2025 Advanced Micro Devices,Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Copyright (c) 2023 潘其威(William)
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import copy
import fnmatch
import math
import time
from functools import partial
from types import TracebackType

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from quark.shares.utils.log import ScreenLogger
from quark.torch.algorithm.blockwise_tuning.blockwise_utils import block_forward
from quark.torch.algorithm.processor import BaseAlgoProcessor
from quark.torch.algorithm.utils.module import get_device, get_named_quant_linears, move_to_device
from quark.torch.algorithm.utils.prepare import init_blockwise_algo, init_device_map, reset_model_kv_cache
from quark.torch.algorithm.utils.utils import clear_memory
from quark.torch.quantization.config.config import GPTAQConfig, QuantizationSpec
from quark.torch.quantization.config.type import QSchemeType
from quark.torch.quantization.observer.observer import PerChannelMinMaxObserver
from quark.torch.quantization.tensor_quantize import FakeQuantizeBase

logger = ScreenLogger(__name__)

__all__ = ["GptaqProcessor"]

CPU = torch.device("cpu")
META = torch.device("meta")


class Gptaq:
    """
    Handles the core Gptaq logic, an advanced post-training quantization algorithm. Implemented as proposed in https://arxiv.org/pdf/2504.02692
    """

    def __init__(self, layer: nn.Module) -> None:
        self.layer = layer
        self.device = self.layer.weight.device
        self.columns = layer.weight.data.shape[1]
        self.rows = layer.weight.data.shape[0]
        if self.device == META:
            self.device = self.layer._hf_hook.execution_device
        self.H: torch.Tensor | None = torch.zeros((self.columns, self.columns), device=self.device, dtype=torch.float32)
        # Referred to as `∆(XX.T)` in GPTAQ paper
        self.delta_X_Xt: torch.Tensor | None = torch.zeros(
            (self.columns, self.columns), device=self.device, dtype=torch.float32
        )
        self.nsamples = 0
        self.q_input: torch.Tensor | None = None
        self.quantizer = layer._weight_quantizer
        self.batch_size = None

        self.original_qspec = self.layer._weight_quantizer.observer.qspec
        # for per group minmaxobserver: group_size > 1 and group_size == -1
        if self.original_qspec.qscheme == QSchemeType.per_group:
            self.adjusted_qspec = QuantizationSpec(
                dtype=self.original_qspec.dtype,
                qscheme=QSchemeType.per_channel,
                observer_cls=PerChannelMinMaxObserver,
                symmetric=self.original_qspec.symmetric,
                scale_type=self.original_qspec.scale_type,
                round_method=self.original_qspec.round_method,  # useless for perchannel
                ch_axis=0,
                is_dynamic=self.original_qspec.is_dynamic,
                mx_element_dtype=self.original_qspec.mx_element_dtype,
                scale_format=self.original_qspec.scale_format,
                scale_calculation_mode=self.original_qspec.scale_calculation_mode,
            )
            self.quantizer = FakeQuantizeBase.get_fake_quantize(self.adjusted_qspec, self.device)
        # pertensor & perchannel
        else:
            self.quantizer = layer._weight_quantizer

    def add_batch_quantized_inp(self, quant_inp: torch.Tensor, out: torch.Tensor, name: str) -> None:
        assert self.H is not None
        quant_inp = quant_inp.float()

        if len(quant_inp.shape) == 2:
            quant_inp = quant_inp.unsqueeze(0)
        batch_size = quant_inp.shape[0]

        if isinstance(self.layer, nn.Linear):
            if len(quant_inp.shape) == 3:
                quant_inp = quant_inp.reshape((-1, quant_inp.shape[-1]))
            quant_inp = quant_inp.t()

        # H = \tilde{X} @ \tilde{X}^T
        self.nsamples += batch_size
        self.H *= (self.nsamples - batch_size) / self.nsamples
        self.delta_X_Xt *= (self.nsamples - batch_size) / (self.nsamples)

        quant_inp = math.sqrt(2 / self.nsamples) * quant_inp
        self.H += quant_inp.matmul(quant_inp.t())

        self.q_input = quant_inp
        self.batch_size = batch_size

    def add_batch_nonquantized_inp(self, original_input: torch.Tensor, out: torch.Tensor, name: str) -> None:
        assert self.q_input is not None
        assert self.batch_size is not None
        original_input = original_input.float()

        if len(original_input.shape) == 2:
            original_input = original_input.unsqueeze(0)

        if isinstance(self.layer, nn.Linear):
            if len(original_input.shape) == 3:
                original_input = original_input.reshape((-1, original_input.shape[-1]))
            original_input = original_input.t()
        original_input = math.sqrt(2 / self.nsamples) * original_input
        delta_input = original_input - self.q_input

        self.delta_X_Xt += delta_input.matmul(self.q_input.t())

    def fasterquant(
        self, blocksize: int, percdamp: float, alpha: float, group_size: int, actorder: bool, static_groups: bool
    ) -> None:
        assert self.H is not None

        per_group = group_size is not None and group_size > 0

        if get_device(self.layer) == META:  # get from cpu dict
            W = self.layer._hf_hook.weights_map["weight"].data.to(self.layer._hf_hook.execution_device)
        else:
            W = self.layer.weight.data.clone()

        orig_dtype = W.dtype
        W = W.float()

        tick = time.time()

        H = self.H
        del self.H
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0
        self.delta_X_Xt[:, dead] = 0

        scale: list[torch.Tensor] = []
        zero: list[torch.Tensor] = []

        quantizers = []
        if per_group:
            if static_groups:
                # only pergroup group_size > 0 need static_group
                # if not static, we will create quantizer for pergroup (groupsize > 0) in the following codes.
                for i in range(0, self.columns, group_size):
                    quantizer = copy.deepcopy(self.quantizer)  # TODO: this is very slow as well!
                    quantizer.observe(W[:, i : (i + group_size)])
                    quantizers.append(quantizer)
                    scale.append(quantizer.scale)
                    zero.append(quantizer.zero_point)
            else:
                quantizers.append(self.quantizer)
        else:
            # per-tensor, per-channel, and group_size = -1 cases.
            self.quantizer.observe(W)
            quantizers.append(self.quantizer)
            scale.append(self.quantizer.scale)
            zero.append(self.quantizer.zero_point)

        if actorder:
            perm = torch.argsort(torch.diag(H), descending=True)
            W = W[:, perm]
            H = H[perm][:, perm]
            self.delta_X_Xt = self.delta_X_Xt[perm][:, perm]
            invperm = torch.argsort(perm)
        else:
            perm = None

        Losses = torch.zeros_like(W)
        Q = torch.zeros_like(W)

        damp = percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(self.columns, device=self.device)
        H[diag, diag] += damp
        Hinv = torch.linalg.cholesky(H)
        Hinv = torch.cholesky_inverse(Hinv)
        Hinv = torch.linalg.cholesky(Hinv, upper=True)

        L = Hinv.T
        P = alpha * ((self.delta_X_Xt @ L).triu_(diagonal=1)) @ L.T
        del self.delta_X_Xt

        for i1 in range(0, self.columns, blocksize):
            i2 = min(i1 + blocksize, self.columns)
            count = i2 - i1

            W1 = W[:, i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            Losses1 = torch.zeros_like(W1)
            L1T = L.T[i1:i2, i1:i2]
            P1 = P[i1:i2, i1:i2]

            now_group = -1
            quantizer = quantizers[0] if (group_size and group_size > 0 and not static_groups) else None

            for i in range(count):
                w = W1[:, i]
                d = L1T[i, i]

                if group_size is not None and group_size > 0:
                    if not static_groups:
                        col_idx = i1 + i
                        group_idx = col_idx // group_size
                        if group_idx != now_group:
                            # finalize previous group's params
                            if now_group != -1:
                                if quantizer is None:
                                    quantizer = quantizers[0]
                                scale.append(quantizer.scale)
                                zero.append(quantizer.zero_point)
                            # observe the new group
                            group_start = group_idx * group_size
                            group_end = min((group_idx + 1) * group_size, self.columns)
                            quantizer = quantizers[0]
                            quantizer.observer.reset_min_max_vals()
                            quantizer.observe(W[:, group_start:group_end])
                            now_group = group_idx
                    else:
                        idx = i1 + i
                        if actorder:
                            idx = perm[idx]
                        quantizer = quantizers[idx // group_size]
                else:
                    quantizer = quantizers[0]

                q = quantizer.fake_quantize_with_qparams(
                    w.unsqueeze(1), scale=quantizer.scale, zero_point=quantizer.zero_point
                ).squeeze(1)
                Q1[:, i] = q
                Losses1[:, i] = (w - q) ** 2 / d**2

                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(L1T[i, i:].unsqueeze(0)) - w.unsqueeze(1).matmul(
                    P1[i, i:].unsqueeze(0)
                )
                Err1[:, i] = err1
                # if dynamic per-group, push the last group's params
                if group_size is not None and group_size > 0 and not static_groups and now_group != -1:
                    scale.append(quantizer.scale)
                    zero.append(quantizer.zero_point)

            Q[:, i1:i2] = Q1
            Losses[:, i1:i2] = Losses1 / 2

            W[:, i2:] -= Err1.matmul(L.T[i1:i2, i2:]) - W1.matmul(P[i1:i2, i2:])

        if torch.cuda.is_available():
            torch.cuda.synchronize(Q.device)

        logger.info(f"duration: {(time.time() - tick)}")

        group_size_for_order = group_size if per_group else self.columns
        if static_groups and actorder:
            g_idx = perm // group_size_for_order

            Q = Q[:, invperm]
            g_idx = g_idx[invperm]

        if get_device(self.layer) == META:
            # Directly replace weight in dict with qweight
            self.layer._hf_hook.weights_map["weight"].data = Q.reshape(self.layer.weight.shape).to(orig_dtype).to("cpu")
        else:
            self.layer.weight.data = Q.reshape(self.layer.weight.shape).type_as(self.layer.weight.data)

        per_group = group_size is not None and group_size > 0
        if per_group:
            self.layer._weight_quantizer.scale = torch.cat([s.view(-1, 1) for s in scale], dim=1)
            self.layer._weight_quantizer.zero_point = torch.cat([z.view(-1, 1) for z in zero], dim=1)
        elif group_size == -1:
            self.layer._weight_quantizer.scale = self.quantizer.scale
            self.layer._weight_quantizer.zero_point = self.quantizer.zero_point

    def free(self) -> None:
        self.H = None
        self.delta_X_Xt = None
        self.q_input = None
        clear_memory()


class GptaqProcessor(BaseAlgoProcessor):
    def __init__(self, model: nn.Module, quant_algo_config: GPTAQConfig, data_loader: DataLoader[torch.Tensor]) -> None:
        self.model = model
        self.block_size = quant_algo_config.block_size
        self.alpha = quant_algo_config.alpha
        self.percdamp = quant_algo_config.damp_percent
        self.act_order = quant_algo_config.desc_act
        self.static_groups = quant_algo_config.static_groups
        self.inside_layer_modules = quant_algo_config.inside_layer_modules
        self.model_decoder_layers = quant_algo_config.model_decoder_layers
        self.data_loader = data_loader
        self.device_map = init_device_map(self.model)
        self.modules, self.module_kwargs, self.inps = init_blockwise_algo(
            self.model, self.model_decoder_layers, self.data_loader
        )

    def apply(self) -> None:
        num_batches = len(self.inps)
        layer_inputs = [inp.clone() for inp in self.inps]
        orig_layer_inputs = [inp.clone() for inp in self.inps]
        layer_outputs: list[torch.Tensor] = []
        orig_layer_outputs: list[torch.Tensor] = []
        forward_pass_use_cache = reset_model_kv_cache(self.model, use_cache=False)

        for i in tqdm(range(len(self.modules)), desc="Applying Gptaq on layers"):
            logger.info(f"Start quantizing layer {i + 1}/{len(self.modules)}")
            self.register_original_weights(self.modules[i])
            layer = self.modules[i]

            force_layer_back_to_cpu = False
            if get_device(layer) == CPU:
                move_to_device(layer, self.device_map[f"{self.model_decoder_layers}.{i}"])
                force_layer_back_to_cpu = True
            current_layer_device = (
                get_device(layer) if not get_device(layer) == META else layer._hf_hook.execution_device
            )

            # all_inner_layer_modules.keys: ['self_attn.k_proj', 'feed_forward.experts.0.gate_proj', 'feed_forward.experts.1.gate_proj', ...]
            all_inner_layer_modules = get_named_quant_linears(layer)
            assert self.inside_layer_modules is not None
            inner_layer_module_names: list[str] = self.inside_layer_modules

            # inner_layer_module_names: ['self_attn.k_proj', 'mlp.down_proj', ...]
            for layer_name in inner_layer_module_names:
                # handle both dense and moe layers, e.g. feed_forward.experts.*.down_proj are grouped into mlp.down_proj
                matched_names = fnmatch.filter(all_inner_layer_modules.keys(), "*" + layer_name)
                grouped_inner_layers = {
                    inner_layer: all_inner_layer_modules[inner_layer]
                    for inner_layer in matched_names
                    if getattr(all_inner_layer_modules[inner_layer], "_weight_quantizer", None) is not None
                }

                gptaq = {}
                for inner_layer in grouped_inner_layers:
                    gptaq[inner_layer] = Gptaq(grouped_inner_layers[inner_layer])

                # Process one sample at a time to ensure the quantized input from each sample's
                # quantized forward pass is available for the corresponding G calculation
                for batch_idx in range(num_batches):
                    # block_forward expectes List[torch.Tensor] as input.
                    # tensor shape: [1, seq_length, dim]
                    batch_input = [layer_inputs[batch_idx]]
                    orig_batch_input = [orig_layer_inputs[batch_idx]]

                    # define hook to collect H = \tilde{X} @ \tilde{X}^T
                    def add_batch_hook_quantized(
                        module: nn.Module, inp: torch.Tensor, out: torch.Tensor, algo_instance: nn.Module
                    ) -> None:
                        algo_instance.add_batch_quantized_inp(inp[0].data, out.data, name)

                    # define hook to collect G = X @ \tilde{X}^T
                    def add_batch_hook_nonquantized(
                        module: nn.Module, inp: torch.Tensor, out: torch.Tensor, algo_instance: nn.Module
                    ) -> None:
                        algo_instance.add_batch_nonquantized_inp(inp[0].data, out.data, name)

                    hook_handles_H = []
                    for name in grouped_inner_layers:
                        hook_handles_H.append(
                            grouped_inner_layers[name].register_forward_hook(
                                partial(add_batch_hook_quantized, algo_instance=gptaq[name])
                            )
                        )

                    # calculate H = \tilde{X} @ \tilde{X}^T
                    _ = block_forward(
                        layer=layer,
                        module_kwargs=self.module_kwargs,
                        num_batches=1,
                        device=current_layer_device,
                        layer_inputs=batch_input,  # type: ignore[arg-type]
                        fp_layer_outputs=[],
                        cache_examples_on_gpu=True,
                    )

                    for hook in hook_handles_H:
                        hook.remove()

                    hook_handles_G = []
                    for name in grouped_inner_layers:
                        hook_handles_G.append(
                            grouped_inner_layers[name].register_forward_hook(
                                partial(add_batch_hook_nonquantized, algo_instance=gptaq[name])
                            )
                        )

                    with RestoreOriginalWeights(layer):
                        # calculate ∆(XX.T) = (\tilde{X} - X)X^T
                        _ = block_forward(
                            layer=layer,
                            module_kwargs=self.module_kwargs,
                            num_batches=1,
                            device=current_layer_device,
                            layer_inputs=orig_batch_input,  # type: ignore[arg-type]
                            fp_layer_outputs=[],
                            cache_examples_on_gpu=True,
                        )

                    for hook in hook_handles_G:
                        hook.remove()

                # apply gptaq to each inner layer e.g. mlp_down_proj
                for name in grouped_inner_layers:
                    logger.info(f"Quantizing {name} in layer {i + 1}/{len(self.modules)}...")
                    gptaq[name].fasterquant(
                        blocksize=self.block_size,
                        percdamp=self.percdamp,
                        alpha=self.alpha,
                        group_size=grouped_inner_layers[name]._weight_quantizer.group_size,
                        actorder=self.act_order,
                        static_groups=self.static_groups,
                    )
                    gptaq[name].free()

            # get whole decoder layer output
            layer_outputs = block_forward(
                layer,
                self.module_kwargs,
                num_batches,
                current_layer_device,
                layer_inputs,
                layer_outputs,
                cache_examples_on_gpu=True,
            )

            with RestoreOriginalWeights(layer):
                orig_layer_outputs = block_forward(
                    layer,
                    self.module_kwargs,
                    num_batches,
                    current_layer_device,
                    orig_layer_inputs,
                    orig_layer_outputs,
                    cache_examples_on_gpu=True,
                )

            if get_device(layer) != META:
                # if meta, scale and zero point are in execution_device, and weight is in meta, can't change.
                layer = move_to_device(layer, CPU if force_layer_back_to_cpu else current_layer_device)

            del layer
            del gptaq
            del layer_inputs
            self.delete_original_weight_buffer(self.modules[i])
            clear_memory()

            orig_layer_inputs, layer_inputs = orig_layer_outputs, layer_outputs  # noqa: F841
            orig_layer_outputs, layer_outputs = [], []

        reset_model_kv_cache(self.model, use_cache=forward_pass_use_cache)

    @staticmethod
    def register_original_weights(layer: nn.Module) -> None:
        for submodule in layer.modules():
            if hasattr(submodule, "weight"):
                submodule.register_buffer("weight_orig", submodule.weight.detach().clone())

    @staticmethod
    def delete_original_weight_buffer(layer: nn.Module) -> None:
        for submodule in layer.modules():
            if hasattr(submodule, "weight_orig"):
                delattr(submodule, "weight_orig")


class RestoreOriginalWeights:
    """
    Used to temporarily switch layers to use their original (unquantized) weights.
    Useful for collection of cross-correlation matrices that depend on non-quantized values i.e. G = X @ tilde{X}^T
    """

    def __init__(self, module: nn.Module) -> None:
        self.module = module
        self.quantized_weight_states = []  # type: ignore[var-annotated]

    def __enter__(self) -> RestoreOriginalWeights:
        for submodule in self.module.modules():
            if hasattr(submodule, "weight") and hasattr(submodule, "weight_orig"):
                self._swap_to_unquantized_weights(submodule)

        return self

    def _swap_to_unquantized_weights(self, module: nn.Module) -> None:
        quantized_weight_state = {"module": module, "current_weight": module.weight.data}
        self.quantized_weight_states.append(quantized_weight_state)
        module.weight.data = module.weight_orig.data

    def __exit__(
        self, exc_type: type[BaseException] | None, exc_value: BaseException | None, exc_traceback: TracebackType | None
    ) -> None:
        for state in self.quantized_weight_states:
            module = state["module"]
            module.weight.data = state["current_weight"]

        self.quantized_weight_states.clear()
