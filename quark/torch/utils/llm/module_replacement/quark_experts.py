#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Quark expert and router classes with from_hf classmethods for quantization support."""

from typing import Any

import torch
import torch.nn as nn

from quark.common.utils.import_utils import (
    is_accelerate_available,
    is_transformers_available,
    is_transformers_version_higher_or_equal,
)

if is_accelerate_available():
    from accelerate import init_empty_weights
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module
    from accelerate.utils import PrefixedDataset

from quark.common.utils.log import ScreenLogger

if is_transformers_available() and is_transformers_version_higher_or_equal("5.0.0"):
    from transformers.models.qwen3_moe.modeling_qwen3_moe import (  # type: ignore[attr-defined]
        Qwen3MoeExperts,
        Qwen3MoeMLP,
        Qwen3MoeTopKRouter,
    )

if is_transformers_available() and is_transformers_version_higher_or_equal("5.0.0"):
    from transformers.models.llama4.modeling_llama4 import Llama4TextExperts  # type: ignore[attr-defined]
    from transformers.quantizers.base import SequentialLlama4TextExperts  # type: ignore[no-untyped-call]

if is_transformers_available() and is_transformers_version_higher_or_equal("5.0.0"):
    from transformers.models.llama4.configuration_llama4 import Llama4TextConfig  # type: ignore[attr-defined]
    from transformers.models.llama4.modeling_llama4 import Llama4TextMoe  # type: ignore[attr-defined]

if is_transformers_available() and is_transformers_version_higher_or_equal("5.0.0"):
    from transformers.models.gpt_oss.modeling_gpt_oss import (  # type: ignore[attr-defined]
        GptOssExperts,
        GptOssTopKRouter,
    )
    from transformers.models.granitemoehybrid.modeling_granitemoehybrid import (
        GraniteMoeHybridMoE,  # type: ignore[attr-defined]
    )

from .dbrx_expert import fix_dbrx_router
from .preprocess_registry import register_quark_preprocess

if is_transformers_available():
    from transformers.models.dbrx.modeling_dbrx import DbrxRouter  # type: ignore[attr-defined]

logger = ScreenLogger(__name__)


# -----------------------------------------------------------------------------
# Weight sync and forward helpers (extracted from replacement_utils)
# -----------------------------------------------------------------------------


def _moe_experts_sync_weights_to_linear(
    replace_module: nn.Module,
    original_module: nn.Module,
    model_type: str,
) -> bool:
    """
    Copy fused weights from original_module into replace_module's per-expert Linear layers.
    Returns True if synced; returns False if fused weights are still on 'meta' (not materialized).
    """
    if getattr(replace_module, "_weights_synced", False):
        return True

    W_gate_up = getattr(original_module, "gate_up_proj", None)
    b_gate_up = getattr(original_module, "gate_up_proj_bias", None)
    W_down = getattr(original_module, "down_proj", None)
    b_down = getattr(original_module, "down_proj_bias", None)

    if W_gate_up is None or W_down is None:
        return False

    if W_gate_up.device.type == "meta" or W_down.device.type == "meta" or W_gate_up.numel() == 0 or W_down.numel() == 0:
        return False

    with torch.no_grad():
        for expert_index in range(replace_module.num_experts):
            expert_module = getattr(replace_module, str(expert_index))
            expert_gate_up_proj_weight = W_gate_up[expert_index].to(W_gate_up.device)

            if model_type == "gpt_oss":
                expert_gate_up_proj_weight = expert_gate_up_proj_weight.t()

            if hasattr(expert_module, "gate_up_proj"):
                expert_module.gate_up_proj.weight.data.copy_(expert_gate_up_proj_weight)
                if b_gate_up is not None:
                    expert_module.gate_up_proj.bias.data.copy_(b_gate_up[expert_index].to(b_gate_up.device))
            elif hasattr(expert_module, "gate_proj") and hasattr(expert_module, "up_proj"):
                intermediate_size = expert_gate_up_proj_weight.shape[0] // 2
                gate_weight = expert_gate_up_proj_weight[:intermediate_size, :]
                up_weight = expert_gate_up_proj_weight[intermediate_size:, :]
                expert_module.gate_proj.weight.data.copy_(gate_weight)
                expert_module.up_proj.weight.data.copy_(up_weight)
                if b_gate_up is not None:
                    gate_bias = b_gate_up[expert_index][:intermediate_size].to(b_gate_up.device)
                    up_bias = b_gate_up[expert_index][intermediate_size:].to(b_gate_up.device)
                    expert_module.gate_proj.bias.data.copy_(gate_bias)
                    expert_module.up_proj.bias.data.copy_(up_bias)
            else:
                raise AttributeError("Expert module has neither 'gate_up_proj' nor 'gate_proj'/'up_proj' attributes")

            expert_down_proj_weight = W_down[expert_index].to(W_down.device)
            if model_type == "gpt_oss":
                expert_down_proj_weight = expert_down_proj_weight.t()
            expert_module.down_proj.weight.data.copy_(expert_down_proj_weight)
            if b_down is not None:
                expert_module.down_proj.bias.data.copy_(b_down[expert_index].to(W_down.device))

        replace_module._weights_synced = True
        return True


# -----------------------------------------------------------------------------
# QuarkQwen3MoeExperts
# -----------------------------------------------------------------------------


if is_transformers_available() and is_transformers_version_higher_or_equal("5.0.0"):

    @register_quark_preprocess(Qwen3MoeExperts)
    class QuarkQwen3MoeExperts(nn.Module):
        def __init__(
            self,
            num_experts: int,
            intermediate_dim: int,
            config: Any = None,
            device: torch.device | None = None,
            dtype: torch.dtype | None = None,
        ) -> None:
            """Initialize QuarkQwen3MoeExperts with per-expert MLP modules.
            Args:
                num_experts: Number of expert modules to create.
                intermediate_dim: Intermediate dimension for each expert MLP.
                config: Configuration object for Qwen3MoeMLP initialization (optional).
                device: Device to place the expert modules on (defaults to CPU).
                dtype: Data type for the expert modules (defaults to default dtype).
            """
            super().__init__()
            self.num_experts = num_experts
            self.intermediate_dim = intermediate_dim
            device = device or torch.device("cpu")
            dtype = dtype or torch.get_default_dtype()
            default_dtype = torch.get_default_dtype()
            torch.set_default_dtype(dtype)
            with torch.device(device):
                for expert_index in range(num_experts):
                    expert_module = Qwen3MoeMLP(config, intermediate_size=intermediate_dim)  # type: ignore[no-untyped-call]
                    setattr(self, str(expert_index), expert_module)
            torch.set_default_dtype(default_dtype)

        def forward(
            self,
            hidden_states: torch.Tensor,
            top_k_index: torch.Tensor,
            top_k_weights: torch.Tensor,
        ) -> torch.Tensor:
            """Forward using per-expert Qwen3MoeMLP with top_k_index and top_k_weights."""
            _, hidden_dim = hidden_states.shape
            routing_weights = top_k_weights
            selected_experts = top_k_index
            final_hidden_states = torch.zeros_like(hidden_states)
            expert_mask = torch.nn.functional.one_hot(selected_experts, num_classes=self.num_experts).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            for expert_idx in expert_hit:
                expert_layer = getattr(self, str(expert_idx.item()))
                idx, top_x = torch.where(expert_mask[expert_idx].squeeze(0))
                current_state = hidden_states[None, top_x].reshape(-1, hidden_dim)
                current_hidden_states = expert_layer(current_state) * routing_weights[top_x, idx, None]
                final_hidden_states.index_add_(0, top_x, current_hidden_states.to(hidden_states.dtype))
            return final_hidden_states

        @classmethod
        @torch.no_grad()
        def from_hf(cls, hf_module: "Qwen3MoeExperts", reload: bool = False) -> "QuarkQwen3MoeExperts":
            """Create new instance from HuggingFace Qwen3MoeExperts with per-expert Qwen3MoeMLP."""
            num_experts = hf_module.num_experts
            expert_dim = hf_module.intermediate_dim
            original_device = hf_module.gate_up_proj.device
            original_dtype = hf_module.gate_up_proj.dtype
            config = getattr(hf_module, "config", None)

            self = cls(
                num_experts=num_experts,
                intermediate_dim=expert_dim,
                config=config,
                device=original_device,
                dtype=original_dtype,
            )

            if not reload and not _moe_experts_sync_weights_to_linear(self, hf_module, "qwen3_moe"):
                raise RuntimeError(
                    "Qwen3MoeExperts weights are on 'meta' (not materialized). "
                    "Move fused parameters to a real device before preprocessing."
                )

            return self


# -----------------------------------------------------------------------------
# QuarkGptOssExperts (5.0.0+)
# -----------------------------------------------------------------------------


if is_transformers_available() and is_transformers_version_higher_or_equal("5.0.0"):

    @register_quark_preprocess(GptOssExperts)
    class QuarkGptOssExperts(nn.Module):
        def __init__(
            self,
            num_experts: int,
            hidden_size: int,
            intermediate_size: int,
            limit: float,
            alpha: float,
            device: torch.device | None = None,
            dtype: torch.dtype | None = None,
        ) -> None:
            super().__init__()
            self.num_experts = num_experts
            self.hidden_size = hidden_size
            self.intermediate_size = intermediate_size
            self.limit = limit
            self.alpha = alpha
            device = device or torch.device("cpu")
            dtype = dtype or torch.get_default_dtype()
            for expert_index in range(num_experts):
                expert_module = nn.Module()
                expert_module.gate_up_proj = nn.Linear(
                    hidden_size, intermediate_size * 2, bias=True, device=device, dtype=dtype
                )
                expert_module.down_proj = nn.Linear(
                    intermediate_size, hidden_size, bias=True, device=device, dtype=dtype
                )
                setattr(self, str(expert_index), expert_module)

        def forward(
            self,
            hidden_states: torch.Tensor,
            router_indices: torch.Tensor | None = None,
            routing_weights: torch.Tensor | None = None,
        ) -> torch.Tensor:
            """Forward using per-expert gate_up_proj and down_proj with router_indices/routing_weights."""
            batch_size = hidden_states.shape[0]
            token_states = hidden_states.reshape(-1, self.hidden_size)
            num_tokens = token_states.shape[0]
            if router_indices is None or routing_weights is None:
                raise TypeError("router_indices and routing_weights must be provided for QuarkGptOssExperts.forward")

            is_v5_api = is_transformers_version_higher_or_equal("5.0.0")
            if is_v5_api:
                full_routing_weights = torch.zeros(
                    num_tokens, self.num_experts, device=routing_weights.device, dtype=routing_weights.dtype
                )
                token_idx = (
                    torch.arange(num_tokens, device=routing_weights.device).unsqueeze(1).expand_as(router_indices)
                )
                full_routing_weights[token_idx, router_indices] = routing_weights
                routing_weights = full_routing_weights

            aggregated_states = torch.zeros(
                num_tokens, self.hidden_size, dtype=torch.float32, device=token_states.device
            )
            for i in range(self.num_experts):
                expert_module = getattr(self, str(i))
                gate_up = expert_module.gate_up_proj(token_states)
                gate_output, up_output = gate_up[..., ::2], gate_up[..., 1::2]
                gate_output = gate_output.clamp(max=self.limit)
                up_output = up_output.clamp(min=-self.limit, max=self.limit)
                glu = gate_output * torch.sigmoid(gate_output * self.alpha)
                gated_input = (up_output + 1) * glu
                projected = expert_module.down_proj(gated_input)
                weight = routing_weights[:, i].unsqueeze(-1)
                aggregated_states.add_(projected * weight)

            return aggregated_states.to(token_states.dtype).view(batch_size, -1, self.hidden_size)

        @classmethod
        @torch.no_grad()
        def from_hf(cls, hf_module: "GptOssExperts", reload: bool = False) -> "QuarkGptOssExperts":
            """Create new instance from HuggingFace GptOssExperts."""
            num_experts = hf_module.num_experts
            hidden_size = hf_module.hidden_size
            expert_dim = hf_module.intermediate_size
            original_device = hf_module.gate_up_proj.device
            original_dtype = hf_module.gate_up_proj.dtype
            is_meta = getattr(hf_module.gate_up_proj, "is_meta", False) or original_device == torch.device("meta")
            target_device = original_device if not is_meta else torch.device("meta")

            self = cls(
                num_experts=num_experts,
                hidden_size=hidden_size,
                intermediate_size=expert_dim,
                limit=hf_module.limit,
                alpha=hf_module.alpha,
                device=target_device,
                dtype=original_dtype,
            )

            if not reload and not _moe_experts_sync_weights_to_linear(self, hf_module, "gpt_oss"):
                raise RuntimeError(
                    "GptOssExperts weights are on 'meta' (not materialized). "
                    "Move fused parameters to a real device before preprocessing."
                )

            return self


# -----------------------------------------------------------------------------
# QuarkGraniteMoeHybridMoE (5.0.0+) - mutates in place, returns same module
# -----------------------------------------------------------------------------


if is_transformers_available() and is_transformers_version_higher_or_equal("5.0.0"):

    @register_quark_preprocess(GraniteMoeHybridMoE)
    class QuarkGraniteMoeHybridMoE(nn.Module):
        """Quark replacement for GraniteMoeHybridMoE with separated expert linear layers."""

        def __init__(
            self,
            num_experts: int,
            input_size: int,
            intermediate_size: int,
            output_size: int,
            intermediate_size_out: int,
            device: torch.device | None = None,
            dtype: torch.dtype | None = None,
        ) -> None:
            super().__init__()
            device = device or torch.device("cpu")
            dtype = dtype or torch.get_default_dtype()
            experts = nn.ModuleList()
            for _ in range(num_experts):
                expert_module = nn.Module()
                expert_module.gate_proj = nn.Linear(
                    input_size, intermediate_size // 2, device=device, dtype=dtype, bias=False
                )
                expert_module.up_proj = nn.Linear(
                    input_size, intermediate_size // 2, device=device, dtype=dtype, bias=False
                )
                expert_module.down_proj = nn.Linear(
                    intermediate_size_out // 2, output_size, device=device, dtype=dtype, bias=False
                )
                experts.append(expert_module)
            self.experts = experts

        def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """Forward using separated expert linear layers."""
            batch_size, sequence_length, input_dim = hidden_states.shape
            num_experts = len(self.experts)
            device = hidden_states.device

            if hasattr(self, "router"):
                router_input = hidden_states.view(-1, input_dim)
                index_sorted_experts, batch_index, batch_gates, expert_size, router_logits_flat = self.router(
                    router_input
                )

            hidden_states_flat = hidden_states.view(-1, input_dim)
            final_hidden_states = torch.zeros_like(hidden_states_flat)

            if hasattr(self, "router"):
                expert_inputs = hidden_states_flat[batch_index]
                expert_outputs = []
                gate_weights = []
                start_idx = 0
                for expert_idx in range(num_experts):
                    expert_size_i = expert_size[expert_idx]
                    if expert_size_i == 0:
                        continue
                    expert_input = expert_inputs[start_idx : start_idx + expert_size_i]
                    expert_module = getattr(self.experts, str(expert_idx))
                    chunked_hidden_states = [
                        expert_module.gate_proj(expert_input),
                        expert_module.up_proj(expert_input),
                    ]
                    activated_output = torch.nn.functional.silu(chunked_hidden_states[0]) * chunked_hidden_states[1]
                    expert_output = expert_module.down_proj(activated_output)
                    expert_outputs.append(expert_output)
                    gate_weights.append(batch_gates[start_idx : start_idx + expert_size_i])
                    start_idx += expert_size_i

                if expert_outputs:
                    expert_outputs = torch.cat(expert_outputs, dim=0)
                    gate_weights = torch.cat(gate_weights, dim=0)
                    weighted_outputs = expert_outputs * gate_weights.unsqueeze(1)
                    final_hidden_states = final_hidden_states.index_add_(
                        0, batch_index.to(device), weighted_outputs.to(device)
                    )

            output_hidden_states = final_hidden_states.view(batch_size, sequence_length, input_dim)
            return output_hidden_states

        @classmethod
        @torch.no_grad()
        def from_hf(cls, moe_module: Any, reload: bool = False) -> "QuarkGraniteMoeHybridMoE":
            """Create new instance from HuggingFace GraniteMoeHybridMoE."""
            if not hasattr(moe_module, "input_linear") or not hasattr(moe_module.input_linear, "num_experts"):
                raise AttributeError("GraniteMoeHybridMoE module must have input_linear.num_experts")
            if not hasattr(moe_module.input_linear, "weight"):
                raise AttributeError("GraniteMoeHybridMoE module must have input_linear.weight")
            if not hasattr(moe_module, "output_linear") or not hasattr(moe_module.output_linear, "weight"):
                raise AttributeError("GraniteMoeHybridMoE module must have output_linear.weight")

            num_experts = moe_module.input_linear.num_experts
            input_weight_shape = moe_module.input_linear.weight.shape
            input_size = input_weight_shape[2]
            intermediate_size = input_weight_shape[1]
            output_weight_shape = moe_module.output_linear.weight.shape
            output_size = output_weight_shape[1]
            intermediate_size_out = output_weight_shape[2] * 2

            device = moe_module.input_linear.weight.device
            dtype = moe_module.input_linear.weight.dtype
            is_meta = device == torch.device("meta")
            target_device = device if not is_meta else torch.device("meta")

            self = cls(
                num_experts=num_experts,
                input_size=input_size,
                intermediate_size=intermediate_size,
                output_size=output_size,
                intermediate_size_out=intermediate_size_out,
                device=target_device,
                dtype=dtype,
            )
            self.router = moe_module.router

            if not is_meta:
                input_weights = moe_module.input_linear.weight.data.clone()
                output_weights = moe_module.output_linear.weight.data.clone()
            else:
                input_weights = moe_module.input_linear.weight
                output_weights = moe_module.output_linear.weight

            for expert_idx in range(num_experts):
                expert_module = getattr(self.experts, str(expert_idx))
                expert_input_weight = input_weights[expert_idx]
                weight = expert_input_weight.chunk(2, dim=0)
                expert_module.gate_proj.weight.data.copy_(weight[0])
                expert_module.up_proj.weight.data.copy_(weight[1])
                expert_output_weight = output_weights[expert_idx]
                expert_module.down_proj.weight.data.copy_(expert_output_weight)

            logger.info(f"Successfully replaced {num_experts} experts with separate linear layers")
            return self


# -----------------------------------------------------------------------------
# QuarkGptOssTopKRouter
# -----------------------------------------------------------------------------


if is_transformers_available() and is_transformers_version_higher_or_equal("5.0.0"):

    @register_quark_preprocess(GptOssTopKRouter)
    class QuarkGptOssTopKRouter(nn.Module):
        """Quark replacement for GptOssTopKRouter with linear layer."""

        def __init__(
            self,
            hidden_dim: int,
            num_experts: int,
            top_k: int,
            device: torch.device | None = None,
            dtype: torch.dtype | None = None,
        ) -> None:
            super().__init__()
            self.hidden_dim = hidden_dim
            self.num_experts = num_experts
            self.top_k = top_k
            device = device or torch.device("cpu")
            dtype = dtype or torch.get_default_dtype()
            self.linear = nn.Linear(hidden_dim, num_experts, bias=True, device=device, dtype=dtype)

        @property
        def weight(self) -> torch.nn.Parameter:
            return self.linear.weight

        @property
        def bias(self) -> torch.nn.Parameter | None:
            return self.linear.bias

        def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Router forward with linear layer."""
            router_logits = self.linear(hidden_states)  # (num_tokens, num_experts)
            router_top_value, router_indices = torch.topk(router_logits, self.top_k, dim=-1)  # (num_tokens, top_k)
            router_scores = torch.nn.functional.softmax(router_top_value, dim=1, dtype=router_top_value.dtype)
            return router_logits, router_scores, router_indices

        @classmethod
        @torch.no_grad()
        def from_hf(cls, router: "GptOssTopKRouter", reload: bool = False) -> "QuarkGptOssTopKRouter":
            """Create new instance from HuggingFace GptOssTopKRouter."""
            device = router.weight.device
            dtype = router.weight.dtype
            self = cls(
                hidden_dim=router.hidden_dim,
                num_experts=router.num_experts,
                top_k=router.top_k,
                device=device,
                dtype=dtype,
            )
            self.linear.weight.data.copy_(router.weight.data)
            self.linear.bias.data.copy_(router.bias.data)
            return self

# -----------------------------------------------------------------------------
# QuarkLlama4TextMoe (5.0.0+)
# -----------------------------------------------------------------------------


if is_transformers_available() and is_transformers_version_higher_or_equal("5.0.0"):

    @register_quark_preprocess(Llama4TextMoe)
    class QuarkLlama4TextMoe(nn.Module):
        """Quark replacement for Llama4TextMoe with SequentialLlama4TextExperts."""

        @staticmethod
        def _build_config_from_moe_module(moe_model: "Llama4TextMoe") -> "Llama4TextConfig":
            """Best-effort fallback when Llama4TextMoe.config is missing."""
            experts = moe_model.experts
            router = getattr(moe_model, "router", None)
            shared_expert = getattr(moe_model, "shared_expert", None)

            hidden_size = getattr(moe_model, "hidden_dim", None)
            if hidden_size is None:
                hidden_size = getattr(experts, "hidden_size", None)
            if hidden_size is None and router is not None:
                hidden_size = getattr(router, "in_features", None)
            if hidden_size is None and shared_expert is not None and hasattr(shared_expert, "gate_proj"):
                hidden_size = shared_expert.gate_proj.in_features

            intermediate_size = getattr(experts, "intermediate_size", None)
            if intermediate_size is None and shared_expert is not None and hasattr(shared_expert, "gate_proj"):
                intermediate_size = shared_expert.gate_proj.out_features

            num_local_experts = getattr(moe_model, "num_experts", None)
            if num_local_experts is None:
                num_local_experts = getattr(experts, "num_experts", None)
            if num_local_experts is None and router is not None:
                num_local_experts = getattr(router, "num_experts", None) or getattr(router, "out_features", None)

            num_experts_per_tok = getattr(moe_model, "top_k", None)
            if num_experts_per_tok is None and router is not None:
                num_experts_per_tok = getattr(router, "top_k", None)

            if (
                hidden_size is None
                or intermediate_size is None
                or num_local_experts is None
                or num_experts_per_tok is None
            ):
                raise ValueError("Unable to synthesize Llama4TextConfig from module attributes.")

            hidden_act = "silu"
            if shared_expert is not None and hasattr(shared_expert, "activation_fn"):
                activation_fn_name = type(shared_expert.activation_fn).__name__.lower()
                if "gelu" in activation_fn_name:
                    hidden_act = "gelu"

            return Llama4TextConfig(
                hidden_size=int(hidden_size),
                intermediate_size=int(intermediate_size),
                num_local_experts=int(num_local_experts),
                num_experts_per_tok=int(num_experts_per_tok),
                hidden_act=hidden_act,
            )

        def __init__(
            self,
            config: "Llama4TextConfig",
            device: torch.device | None = None,
            dtype: torch.dtype | None = None,
        ) -> None:
            super().__init__()
            self.top_k = config.num_experts_per_tok
            self.hidden_dim = config.hidden_size
            self.num_experts = config.num_local_experts
            device = device or torch.device("cpu")
            dtype = dtype or torch.get_default_dtype()
            if is_accelerate_available():
                with init_empty_weights():
                    self.experts = SequentialLlama4TextExperts(config)  # type: ignore[no-untyped-call]
            else:
                self.experts = SequentialLlama4TextExperts(config)  # type: ignore[no-untyped-call]

        def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """Forward: router -> experts -> shared_expert. Same interface as Llama4TextMoe."""
            hidden_states = hidden_states.reshape(-1, self.hidden_dim)
            router_scores, router_logits = self.router(hidden_states)
            routed_in = hidden_states.repeat(router_scores.shape[1], 1)
            routed_in = routed_in * router_scores.transpose(0, 1).reshape(-1, 1)
            routed_out = self.experts(routed_in)
            out = self.shared_expert(hidden_states)
            out.add_(routed_out.reshape(router_scores.shape[1], -1, routed_out.shape[-1]).sum(dim=0))
            return out, router_logits

        @classmethod
        @torch.no_grad()
        def from_hf(cls, moe_model: "Llama4TextMoe", reload: bool = False) -> "QuarkLlama4TextMoe":
            """Create new instance from HuggingFace Llama4TextMoe with SequentialLlama4TextExperts."""
            if not isinstance(moe_model.experts, Llama4TextExperts):
                raise TypeError(
                    f"Expected moe_model.experts to be Llama4TextExperts, but got {type(moe_model.experts)}"
                )

            config = getattr(moe_model, "config", None) or getattr(moe_model.experts, "config", None)
            if config is None:
                config = cls._build_config_from_moe_module(moe_model)
                logger.warning("Llama4TextMoe config missing; synthesized fallback Llama4TextConfig from module attrs.")

            old_experts = moe_model.experts
            device = old_experts.gate_up_proj.device
            dtype = old_experts.gate_up_proj.dtype
            intermediate_size = config.intermediate_size

            self = cls(config=config, device=device, dtype=dtype)
            self.router = moe_model.router
            self.shared_expert = moe_model.shared_expert

            if reload:
                # In reload flow we only need module structure; weights are loaded
                # from safetensors into the new module afterwards.
                return self

            logger.info("Replacing Llama4TextExperts with SequentialLlama4TextExperts...")
            if device == torch.device("meta"):
                gate_up_weights = old_experts._hf_hook.weights_map["gate_up_proj"]
                down_weights = old_experts._hf_hook.weights_map["down_proj"]
            else:
                gate_up_weights = old_experts.gate_up_proj.data
                down_weights = old_experts.down_proj.data

            for i in range(config.num_local_experts):
                mlp_expert = self.experts[i]
                expert_gate_up_w = gate_up_weights[i].t().contiguous()
                down_w = down_weights[i].t().contiguous()
                gate_w = expert_gate_up_w[:intermediate_size, :]
                up_w = expert_gate_up_w[intermediate_size:, :]

                if device == torch.device("meta") and is_accelerate_available():
                    hook = old_experts._hf_hook
                    dataset = hook.weights_map.dataset
                    layer_value = [gate_w, up_w, down_w]
                    for layer_idx, layer_name in enumerate(["gate_proj", "up_proj", "down_proj"]):
                        prefix = f"{hook.weights_map.prefix}{i}.{layer_name}."
                        prefixed_weights_map = PrefixedDataset(dataset, prefix)
                        full_name = f"{prefix}weight"
                        dataset.all_keys.append(full_name)
                        dataset.state_dict[full_name] = layer_value[layer_idx]
                        quark_hook = AlignDevicesHook(
                            execution_device=hook.execution_device,
                            offload=hook.offload,
                            io_same_device=hook.io_same_device,
                            weights_map=prefixed_weights_map,
                            offload_buffers=hook.offload_buffers,
                            place_submodules=hook.place_submodules,
                            skip_keys=hook.skip_keys,
                            tied_params_map=hook.tied_params_map,
                        )
                        if hasattr(mlp_expert, layer_name):
                            layer = getattr(mlp_expert, layer_name)
                            add_hook_to_module(layer, quark_hook)
                elif device != torch.device("meta"):
                    if hasattr(mlp_expert, "gate_proj") and mlp_expert.gate_proj is not None:
                        mlp_expert.gate_proj.weight = nn.Parameter(gate_w, requires_grad=False).to(device)
                    if hasattr(mlp_expert, "up_proj") and mlp_expert.up_proj is not None:
                        mlp_expert.up_proj.weight = nn.Parameter(up_w, requires_grad=False).to(device)
                    if hasattr(mlp_expert, "down_proj") and mlp_expert.down_proj is not None:
                        mlp_expert.down_proj.weight = nn.Parameter(down_w, requires_grad=False).to(device)
                else:
                    raise TypeError("accelerate is needed for meta device")

            if device == torch.device("meta"):
                prefix = old_experts._hf_hook.weights_map.prefix
                del old_experts._hf_hook.weights_map.dataset.state_dict[f"{prefix}gate_up_proj"]
                del old_experts._hf_hook.weights_map.dataset.state_dict[f"{prefix}down_proj"]
                old_experts._hf_hook.weights_map.dataset.all_keys.remove(f"{prefix}gate_up_proj")
                old_experts._hf_hook.weights_map.dataset.all_keys.remove(f"{prefix}down_proj")

            logger.info("Successfully replaced experts with SequentialLlama4TextExperts.")
            torch.cuda.empty_cache()
            return self


# -----------------------------------------------------------------------------
# QuarkDbrxRouter
# -----------------------------------------------------------------------------


if is_transformers_available() and is_transformers_version_higher_or_equal("5.0.0"):

    @register_quark_preprocess(DbrxRouter)
    class QuarkDbrxRouter(nn.Module):
        """Quark wrapper for DbrxRouter with dimension fix applied."""

        def __init__(self, router: "DbrxRouter") -> None:
            super().__init__()
            self.router = router

        def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """Delegate to fixed router."""
            return self.router(hidden_states)

        @classmethod
        def from_hf(cls, router: "DbrxRouter", model_hidden_size: int, reload: bool = False) -> "QuarkDbrxRouter":
            """Fix router and wrap in QuarkDbrxRouter."""
            fix_dbrx_router(router, model_hidden_size)
            return cls(router=router)

# -----------------------------------------------------------------------------
# QuarkQwen3MoeTopKRouter
# -----------------------------------------------------------------------------


if is_transformers_available() and is_transformers_version_higher_or_equal("5.0.0"):

    @register_quark_preprocess(Qwen3MoeTopKRouter)
    class QuarkQwen3MoeTopKRouter(nn.Module):
        """Quark replacement for Qwen3MoeTopKRouter with linear layer."""

        def __init__(
            self,
            hidden_dim: int,
            num_experts: int,
            top_k: int,
            norm_topk_prob: bool = False,
            device: torch.device | None = None,
            dtype: torch.dtype | None = None,
        ) -> None:
            """
            Initialize the QuarkQwen3MoeTopKRouter.
            Args:
                hidden_dim: Dimension of the hidden states.
                num_experts: Total number of experts in the MoE layer.
                top_k: Number of top experts to select for routing.
                norm_topk_prob: Whether to normalize the top-k probabilities. Defaults to False.
                device: Device on which to initialize the module. Defaults to CPU if None.
                dtype: Data type for the module parameters. Defaults to default dtype if None.
            """
            super().__init__()
            self.hidden_dim = hidden_dim
            self.num_experts = num_experts
            self.top_k = top_k
            self.norm_topk_prob = norm_topk_prob
            device = device or torch.device("cpu")
            dtype = dtype or torch.get_default_dtype()
            self.linear = nn.Linear(hidden_dim, num_experts, bias=False, device=device, dtype=dtype)

        def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Router forward with linear layer."""
            hidden_states = hidden_states.reshape(-1, self.hidden_dim)
            router_logits = self.linear(hidden_states)
            router_logits = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)
            router_top_value, router_indices = torch.topk(router_logits, self.top_k, dim=-1)
            if self.norm_topk_prob:
                router_top_value /= router_top_value.sum(dim=-1, keepdim=True)
            router_top_value = router_top_value.to(router_logits.dtype)
            router_scores = router_top_value
            return router_logits, router_scores, router_indices

        @classmethod
        @torch.no_grad()
        def from_hf(cls, router: "Qwen3MoeTopKRouter", reload: bool = False) -> "QuarkQwen3MoeTopKRouter":
            """Create new instance from HuggingFace Qwen3MoeTopKRouter."""
            device = router.weight.device
            dtype = router.weight.dtype
            self = cls(
                hidden_dim=router.hidden_dim,
                num_experts=router.num_experts,
                top_k=router.top_k,
                norm_topk_prob=getattr(router, "norm_topk_prob", False),
                device=device,
                dtype=dtype,
            )
            self.linear.weight.data.copy_(router.weight.data)
            return self


if is_transformers_available() and is_transformers_version_higher_or_equal("5.0.0"):
    __all__ = [
        "QuarkQwen3MoeExperts",
        "QuarkQwen3MoeTopKRouter",
        "QuarkGptOssExperts",
        "QuarkGraniteMoeHybridMoE",
        "QuarkGptOssTopKRouter",
        "QuarkLlama4TextMoe",
        "QuarkDbrxRouter",
    ]
