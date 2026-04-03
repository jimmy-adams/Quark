#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Quark expert and router classes with from_hf classmethods for quantization support."""

from typing import Any

import torch
import torch.nn as nn

from quark.common.utils.import_utils import (
    is_transformers_available,
    is_transformers_version_higher_or_equal,
)
from quark.common.utils.log import ScreenLogger

if is_transformers_available() and is_transformers_version_higher_or_equal("5.0.0"):
    from transformers.models.qwen3_moe.modeling_qwen3_moe import (  # type: ignore[attr-defined]
        Qwen3MoeExperts,
        Qwen3MoeMLP,
        Qwen3MoeTopKRouter,
    )

from .preprocess_registry import register_quark_preprocess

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

            assert _moe_experts_sync_weights_to_linear(self, hf_module, "qwen3_moe"), (
                "Qwen3MoeExperts weights are on 'meta' (not materialized). "
                "Move fused parameters to a real device before preprocessing."
            )

            return self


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
        def from_hf(cls, router: "Qwen3MoeTopKRouter") -> "QuarkQwen3MoeTopKRouter":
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
    ]
