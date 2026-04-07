#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Test that Quark preprocess classes produce same forward output as their HF counterparts."""

import pytest
import torch
import torch.nn as nn

from quark.common.utils.import_utils import (
    is_transformers_available,
    is_transformers_version_higher_or_equal,
)
from quark.common.utils.testing_utils import torch_device

# Import to trigger Quark class registration
from quark.torch.utils.llm.module_replacement import quark_experts  # noqa: F401
from quark.torch.utils.llm.module_replacement.preprocess_registry import PREPROCESS_REGISTRY
from quark.torch.utils.llm.module_replacement.quark_experts import _moe_experts_sync_weights_to_linear


def _get_hf_module(model: torch.nn.Module, module_type: type) -> tuple[str, torch.nn.Module] | None:
    """Find first module of given type in model. Returns (name, module) or None."""
    for name, module in model.named_modules():
        if isinstance(module, module_type):
            return (name, module)
    return None


class _DummyExpertGateUp(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.gate_up_proj = nn.Linear(hidden, 2 * intermediate, bias=True)
        self.down_proj = nn.Linear(intermediate, hidden, bias=True)


class _DummyExpertSplit(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=True)
        self.up_proj = nn.Linear(hidden, intermediate, bias=True)
        self.down_proj = nn.Linear(intermediate, hidden, bias=True)


class _DummyReplaceModule(nn.Module):
    def __init__(self, experts: list[nn.Module]):
        super().__init__()
        self.num_experts = len(experts)
        self._weights_synced = False
        for idx, expert in enumerate(experts):
            setattr(self, str(idx), expert)


class _DummyOriginalModule(nn.Module):
    def __init__(self, gate_up: torch.Tensor | None, down: torch.Tensor | None, gate_up_bias=None, down_bias=None):
        super().__init__()
        if gate_up is not None:
            self.gate_up_proj = gate_up
        if down is not None:
            self.down_proj = down
        self.gate_up_proj_bias = gate_up_bias
        self.down_proj_bias = down_bias


class TestMoeExpertsSyncWeightsToLinear:
    def test_returns_true_if_already_synced(self):
        replace_module = _DummyReplaceModule([_DummyExpertGateUp(hidden=3, intermediate=2)])
        replace_module._weights_synced = True
        original_module = _DummyOriginalModule(
            gate_up=torch.randn(1, 4, 3),
            down=torch.randn(1, 3, 2),
        )
        assert _moe_experts_sync_weights_to_linear(replace_module, original_module, "qwen3_moe")

    def test_returns_false_if_missing_fused_weights(self):
        replace_module = _DummyReplaceModule([_DummyExpertGateUp(hidden=3, intermediate=2)])
        original_module = _DummyOriginalModule(gate_up=None, down=None)
        assert not _moe_experts_sync_weights_to_linear(replace_module, original_module, "qwen3_moe")

    def test_returns_false_for_empty_fused_weights(self):
        replace_module = _DummyReplaceModule([_DummyExpertGateUp(hidden=3, intermediate=2)])
        original_module = _DummyOriginalModule(
            gate_up=torch.empty(0),
            down=torch.empty(0),
        )
        assert not _moe_experts_sync_weights_to_linear(replace_module, original_module, "qwen3_moe")

    def test_copies_gate_up_and_down_weights_and_bias(self):
        hidden, intermediate, num_experts = 3, 2, 2
        replace_module = _DummyReplaceModule(
            [_DummyExpertGateUp(hidden=hidden, intermediate=intermediate) for _ in range(num_experts)]
        )
        gate_up = torch.randn(num_experts, 2 * intermediate, hidden)
        gate_up_bias = torch.randn(num_experts, 2 * intermediate)
        down = torch.randn(num_experts, hidden, intermediate)
        down_bias = torch.randn(num_experts, hidden)
        original_module = _DummyOriginalModule(
            gate_up=gate_up, down=down, gate_up_bias=gate_up_bias, down_bias=down_bias
        )

        assert _moe_experts_sync_weights_to_linear(replace_module, original_module, "qwen3_moe")
        for idx in range(num_experts):
            expert = getattr(replace_module, str(idx))
            torch.testing.assert_close(expert.gate_up_proj.weight, gate_up[idx])
            torch.testing.assert_close(expert.gate_up_proj.bias, gate_up_bias[idx])
            torch.testing.assert_close(expert.down_proj.weight, down[idx])
            torch.testing.assert_close(expert.down_proj.bias, down_bias[idx])

    def test_copies_split_gate_and_up_projections_with_bias(self):
        hidden, intermediate = 3, 2
        replace_module = _DummyReplaceModule([_DummyExpertSplit(hidden=hidden, intermediate=intermediate)])
        gate_up = torch.randn(1, 2 * intermediate, hidden)
        gate_up_bias = torch.randn(1, 2 * intermediate)
        down = torch.randn(1, hidden, intermediate)
        down_bias = torch.randn(1, hidden)
        original_module = _DummyOriginalModule(
            gate_up=gate_up, down=down, gate_up_bias=gate_up_bias, down_bias=down_bias
        )

        assert _moe_experts_sync_weights_to_linear(replace_module, original_module, "qwen3_moe")
        expert = getattr(replace_module, "0")
        torch.testing.assert_close(expert.gate_proj.weight, gate_up[0][:intermediate, :])
        torch.testing.assert_close(expert.up_proj.weight, gate_up[0][intermediate:, :])
        torch.testing.assert_close(expert.gate_proj.bias, gate_up_bias[0][:intermediate])
        torch.testing.assert_close(expert.up_proj.bias, gate_up_bias[0][intermediate:])
        torch.testing.assert_close(expert.down_proj.weight, down[0])
        torch.testing.assert_close(expert.down_proj.bias, down_bias[0])

    def test_gpt_oss_transposes_weights(self):
        hidden, intermediate = 3, 2
        replace_module = _DummyReplaceModule([_DummyExpertGateUp(hidden=hidden, intermediate=intermediate)])
        gate_up = torch.randn(1, hidden, 2 * intermediate)
        down = torch.randn(1, intermediate, hidden)
        original_module = _DummyOriginalModule(gate_up=gate_up, down=down)

        assert _moe_experts_sync_weights_to_linear(replace_module, original_module, "gpt_oss")
        expert = getattr(replace_module, "0")
        torch.testing.assert_close(expert.gate_up_proj.weight, gate_up[0].t())
        torch.testing.assert_close(expert.down_proj.weight, down[0].t())

    def test_raises_when_expert_has_no_supported_projection_attributes(self):
        class _UnsupportedExpert(nn.Module):
            def __init__(self, hidden: int, intermediate: int):
                super().__init__()
                self.down_proj = nn.Linear(intermediate, hidden, bias=True)

        replace_module = _DummyReplaceModule([_UnsupportedExpert(hidden=3, intermediate=2)])
        original_module = _DummyOriginalModule(
            gate_up=torch.randn(1, 4, 3),
            down=torch.randn(1, 3, 2),
        )
        with pytest.raises(AttributeError, match="neither 'gate_up_proj' nor 'gate_proj'/'up_proj'"):
            _moe_experts_sync_weights_to_linear(replace_module, original_module, "qwen3_moe")


@pytest.mark.skipif(
    not is_transformers_available() or not is_transformers_version_higher_or_equal("5.0.0"),
    reason="transformers >= 5.0.0 required for Qwen3Moe",
)
class TestQuarkQwen3MoeTopKRouter:
    """Test QuarkQwen3MoeTopKRouter forward matches Qwen3MoeTopKRouter."""

    def test_forward_equivalence(self):
        from transformers import AutoModelForCausalLM, Qwen3MoeConfig
        from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeTopKRouter

        config = Qwen3MoeConfig(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_experts=2,
            moe_intermediate_size=64,
            num_experts_per_tok=1,
            experts_implementation="eager",
        )
        model = AutoModelForCausalLM.from_config(config).to(torch_device).eval()
        result = _get_hf_module(model, Qwen3MoeTopKRouter)
        assert result is not None, "Qwen3MoeTopKRouter not found in model"
        _, hf_router = result

        quark_router = PREPROCESS_REGISTRY[Qwen3MoeTopKRouter].from_hf(hf_router)

        dtype = next(hf_router.parameters()).dtype
        torch.manual_seed(42)
        batch, seq, hidden = 2, 4, config.hidden_size
        hidden_states = torch.randn(batch, seq, hidden, device=torch_device, dtype=dtype)

        with torch.no_grad():
            hf_out = hf_router(hidden_states)
            quark_out = quark_router(hidden_states)

        for hf_o, q_o in zip(hf_out, quark_out, strict=False):
            torch.testing.assert_close(q_o, hf_o, rtol=1e-5, atol=1e-5)

    def test_forward_with_norm_topk_prob(self):
        from transformers import Qwen3MoeConfig
        from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeTopKRouter

        hidden_dim, num_experts, top_k = 8, 4, 2
        router = (
            Qwen3MoeTopKRouter(
                Qwen3MoeConfig(
                    hidden_size=hidden_dim,
                    num_experts=num_experts,
                    num_experts_per_tok=top_k,
                    norm_topk_prob=True,
                )
            )
            .to(torch_device)
            .eval()
        )
        quark_router = PREPROCESS_REGISTRY[Qwen3MoeTopKRouter].from_hf(router)
        hidden_states = torch.randn(3, hidden_dim, device=torch_device, dtype=router.weight.dtype)
        with torch.no_grad():
            _, router_scores, _ = quark_router(hidden_states)

        score_sums = router_scores.sum(dim=-1)
        torch.testing.assert_close(score_sums, torch.ones_like(score_sums), rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(
    not is_transformers_available() or not is_transformers_version_higher_or_equal("5.0.0"),
    reason="transformers >= 5.0.0 required for Qwen3Moe",
)
class TestQuarkQwen3MoeExperts:
    """Test QuarkQwen3MoeExperts forward matches Qwen3MoeExperts."""

    def test_forward_equivalence(self):
        from transformers import AutoModelForCausalLM, Qwen3MoeConfig
        from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts, Qwen3MoeTopKRouter

        config = Qwen3MoeConfig(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_experts=2,
            moe_intermediate_size=64,
            num_experts_per_tok=1,
            experts_implementation="eager",
        )
        model = AutoModelForCausalLM.from_config(config).to(torch_device).eval()
        result = _get_hf_module(model, Qwen3MoeExperts)
        assert result is not None, "Qwen3MoeExperts not found in model"
        _, hf_experts = result

        quark_experts_mod = PREPROCESS_REGISTRY[Qwen3MoeExperts].from_hf(hf_experts)

        # Get router outputs
        router_result = _get_hf_module(model, Qwen3MoeTopKRouter)
        assert router_result is not None
        _, router = router_result

        dtype = next(hf_experts.parameters()).dtype
        torch.manual_seed(42)
        batch, seq, hidden = 2, 4, config.hidden_size
        hidden_states = torch.randn(batch, seq, hidden, device=torch_device, dtype=dtype)

        with torch.no_grad():
            _, top_k_weights, top_k_index = router(hidden_states.reshape(-1, hidden))
            hf_out = hf_experts(
                hidden_states.reshape(-1, hidden),
                top_k_index,
                top_k_weights,
            )
            quark_out = quark_experts_mod(
                hidden_states.reshape(-1, hidden),
                top_k_index,
                top_k_weights,
            )

        torch.testing.assert_close(quark_out, hf_out, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(
    not is_transformers_available() or not is_transformers_version_higher_or_equal("4.55.1"),
    reason="transformers >= 4.55.1 required for GPT-OSS",
)
class TestQuarkGptOssTopKRouter:
    """Test QuarkGptOssTopKRouter forward matches GptOssTopKRouter semantics."""

    def test_forward_equivalence(self):
        from transformers import AutoModelForCausalLM, GptOssConfig
        from transformers.models.gpt_oss.modeling_gpt_oss import GptOssTopKRouter

        config = GptOssConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            num_local_experts=4,
            num_experts_per_tok=2,
        )
        model = AutoModelForCausalLM.from_config(config).to(torch_device).eval()
        result = _get_hf_module(model, GptOssTopKRouter)
        assert result is not None, "GptOssTopKRouter not found in model"
        _, hf_router = result

        quark_router = PREPROCESS_REGISTRY[GptOssTopKRouter].from_hf(hf_router)
        dtype = hf_router.weight.dtype
        torch.manual_seed(42)
        batch, seq, hidden = 2, 4, config.hidden_size
        hidden_states = torch.randn(batch, seq, hidden, device=torch_device, dtype=dtype)
        hidden_states_flat = hidden_states.reshape(-1, hidden)

        with torch.no_grad():
            hf_logits, hf_scores_topk, hf_indices = hf_router(hidden_states_flat)
            quark_logits, quark_scores_dense, quark_indices = quark_router(hidden_states_flat)

        hf_scores_dense = torch.zeros_like(hf_logits).scatter_(1, hf_indices, hf_scores_topk)
        torch.testing.assert_close(quark_logits, hf_logits, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(quark_indices, hf_indices)
        torch.testing.assert_close(quark_scores_dense, hf_scores_dense, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(
    not is_transformers_available() or not is_transformers_version_higher_or_equal("4.55.1"),
    reason="transformers >= 4.55.1 required for GPT-OSS",
)
class TestQuarkGptOssExperts:
    """Test QuarkGptOssExperts forward matches GptOssExperts."""

    def test_forward_equivalence(self):
        from transformers import AutoModelForCausalLM, GptOssConfig
        from transformers.models.gpt_oss.modeling_gpt_oss import GptOssExperts, GptOssTopKRouter

        config = GptOssConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            num_local_experts=4,
            num_experts_per_tok=2,
        )
        model = AutoModelForCausalLM.from_config(config).to(torch_device).eval()
        experts_result = _get_hf_module(model, GptOssExperts)
        assert experts_result is not None, "GptOssExperts not found in model"
        _, hf_experts = experts_result
        router_result = _get_hf_module(model, GptOssTopKRouter)
        assert router_result is not None, "GptOssTopKRouter not found in model"
        _, hf_router = router_result

        quark_experts_mod = PREPROCESS_REGISTRY[GptOssExperts].from_hf(hf_experts)
        dtype = next(hf_experts.parameters()).dtype
        torch.manual_seed(42)
        batch, seq, hidden = 2, 4, config.hidden_size
        hidden_states = torch.randn(batch, seq, hidden, device=torch_device, dtype=dtype)
        hidden_states_flat = hidden_states.reshape(-1, hidden)

        with torch.no_grad():
            _, top_k_weights, top_k_index = hf_router(hidden_states_flat)
            hf_out = hf_experts(hidden_states_flat, top_k_index, top_k_weights)
            quark_out = quark_experts_mod(hidden_states, top_k_index, top_k_weights)

        torch.testing.assert_close(quark_out, hf_out.view(batch, seq, hidden), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(
    not is_transformers_available() or not is_transformers_version_higher_or_equal("4.55.1"),
    reason="transformers >= 4.55.1 required for GraniteMoeHybrid",
)
class TestQuarkGraniteMoeHybridMoE:
    """Test QuarkGraniteMoeHybridMoE forward matches GraniteMoeHybridMoE output."""

    def test_forward_equivalence(self):
        from transformers import AutoModelForCausalLM
        from transformers.models.granitemoehybrid.configuration_granitemoehybrid import GraniteMoeHybridConfig
        from transformers.models.granitemoehybrid.modeling_granitemoehybrid import GraniteMoeHybridMoE

        config = GraniteMoeHybridConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_local_experts=2,
            num_experts_per_tok=1,
            shared_intermediate_size=16,
            mamba_n_heads=64,
            layer_types=["attention"],
        )
        model = AutoModelForCausalLM.from_config(config).to(torch_device).eval()
        result = _get_hf_module(model, GraniteMoeHybridMoE)
        assert result is not None, "GraniteMoeHybridMoE not found in model"
        _, hf_moe = result

        quark_moe = PREPROCESS_REGISTRY[GraniteMoeHybridMoE].from_hf(hf_moe)
        dtype = next(hf_moe.parameters()).dtype
        torch.manual_seed(42)
        batch, seq, hidden = 2, 4, config.hidden_size
        hidden_states = torch.randn(batch, seq, hidden, device=torch_device, dtype=dtype)

        with torch.no_grad():
            hf_out = hf_moe(hidden_states)
            quark_out = quark_moe(hidden_states)

        hf_hidden = hf_out[0] if isinstance(hf_out, tuple) else hf_out
        quark_hidden, quark_router_logits = quark_out
        torch.testing.assert_close(quark_hidden, hf_hidden, rtol=1e-4, atol=1e-4)
        assert quark_router_logits.shape == (batch, seq, config.num_local_experts)
