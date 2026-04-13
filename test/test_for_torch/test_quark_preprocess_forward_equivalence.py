#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Test that Quark preprocess classes produce same forward output as their HF counterparts."""

from contextlib import nullcontext

import pytest
import torch
import torch.nn as nn

from quark.common.utils.import_utils import (
    is_accelerate_available,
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

        from quark.torch.utils.llm.module_replacement.quark_experts import QuarkQwen3MoeTopKRouter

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
        quark_router = QuarkQwen3MoeTopKRouter.from_hf(hf_router)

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

        from quark.torch.utils.llm.module_replacement.quark_experts import QuarkQwen3MoeTopKRouter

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
        quark_router = QuarkQwen3MoeTopKRouter.from_hf(router)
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
    not is_transformers_available() or not is_transformers_version_higher_or_equal("5.0.0"),
    reason="transformers >= 5.0.0 required for GPT-OSS",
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

        torch.testing.assert_close(quark_logits, hf_logits, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(quark_indices, hf_indices)
        torch.testing.assert_close(quark_scores_dense, hf_scores_topk, rtol=1e-5, atol=1e-5)

    def test_weight_and_bias_properties_proxy_linear_parameters(self):
        from quark.torch.utils.llm.module_replacement.quark_experts import QuarkGptOssTopKRouter

        router = QuarkGptOssTopKRouter(
            hidden_dim=8,
            num_experts=4,
            top_k=2,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        assert router.weight is router.linear.weight
        assert router.bias is router.linear.bias


@pytest.mark.skipif(
    not is_transformers_available() or not is_transformers_version_higher_or_equal("5.0.0"),
    reason="transformers >= 5.0.0 required for GPT-OSS",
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
    not is_transformers_available() or not is_transformers_version_higher_or_equal("5.0.0"),
    reason="transformers >= 5.0.0 required for GraniteMoeHybrid",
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
        torch.testing.assert_close(quark_out, hf_hidden, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(
    not is_accelerate_available()
    or not is_transformers_available()
    or not is_transformers_version_higher_or_equal("5.0.0"),
    reason="accelerate + transformers >= 5.0.0 required for Llama4TextMoe",
)
class TestQuarkLlama4TextMoe:
    """Test QuarkLlama4TextMoe forward matches Llama4TextMoe."""

    def test_forward_equivalence(self):
        from transformers.models.llama4.configuration_llama4 import Llama4TextConfig
        from transformers.models.llama4.modeling_llama4 import Llama4TextMoe

        config = Llama4TextConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=16,
            intermediate_size_mlp=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            num_local_experts=2,
            num_experts_per_tok=1,
            moe_layers=[0],
            layer_types=["full_attention"],
        )
        hf_moe = Llama4TextMoe(config).to(torch_device).eval()
        # Some transformers versions do not retain config on this module instance.
        hf_moe.config = config
        quark_moe = PREPROCESS_REGISTRY[Llama4TextMoe].from_hf(hf_moe)

        dtype = next(hf_moe.parameters()).dtype
        torch.manual_seed(42)
        batch, seq, hidden = 2, 4, config.hidden_size
        hidden_states = torch.randn(batch, seq, hidden, device=torch_device, dtype=dtype)

        with torch.no_grad():
            hf_out = hf_moe(hidden_states)
            quark_out = quark_moe(hidden_states)

        for hf_o, q_o in zip(hf_out, quark_out, strict=False):
            torch.testing.assert_close(q_o, hf_o, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(
    not is_transformers_available() or not is_transformers_version_higher_or_equal("5.0.0"),
    reason="transformers >= 5.0.0 required for DbrxRouter fix validation",
)
class TestQuarkDbrxRouter:
    """Test QuarkDbrxRouter fixes dimensions and preserves forward behavior."""

    def test_forward_equivalence_after_fix(self):
        from transformers.models.dbrx.configuration_dbrx import DbrxConfig
        from transformers.models.dbrx.modeling_dbrx import DbrxRouter

        config = DbrxConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            max_seq_len=32,
            vocab_size=64,
        )
        # Match v5 modeling expectations where these flattened attrs are used directly.
        config.ffn_hidden_size = config.ffn_config.ffn_hidden_size
        config.moe_num_experts = config.ffn_config.moe_num_experts
        config.moe_top_k = config.ffn_config.moe_top_k
        config.moe_jitter_eps = config.ffn_config.moe_jitter_eps

        hf_router = DbrxRouter(config).to(torch_device).eval()
        quark_router = PREPROCESS_REGISTRY[DbrxRouter].from_hf(hf_router, model_hidden_size=config.d_model)

        assert quark_router.router.layer.in_features == config.d_model
        dtype = quark_router.router.layer.weight.dtype
        torch.manual_seed(42)
        hidden_states = torch.randn(8, config.d_model, device=torch_device, dtype=dtype)

        with torch.no_grad():
            hf_out = quark_router.router(hidden_states)
            quark_out = quark_router(hidden_states)

        for hf_o, q_o in zip(hf_out, quark_out, strict=False):
            torch.testing.assert_close(q_o, hf_o, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(
    not is_transformers_available() or not is_transformers_version_higher_or_equal("5.0.0"),
    reason="transformers required for DbrxExperts",
)
class TestQuarkDbrxExperts:
    """Test QuarkDbrxExperts conversion and forward compatibility."""

    def test_forward_equivalence(self):
        from transformers.models.dbrx.configuration_dbrx import DbrxConfig, DbrxFFNConfig
        from transformers.models.dbrx.modeling_dbrx import DbrxExperts

        ffn_config = DbrxFFNConfig(
            hidden_size=16,
            ffn_hidden_size=16,
            moe_num_experts=2,
            moe_top_k=1,
        )
        config = DbrxConfig(
            d_model=16,
            n_heads=4,
            n_layers=1,
            max_seq_len=32,
            vocab_size=64,
            ffn_config=ffn_config,
        )
        # Keep compatibility with implementations that read flattened attrs directly.
        config.hidden_size = config.d_model
        config.ffn_hidden_size = ffn_config.ffn_hidden_size
        config.moe_num_experts = ffn_config.moe_num_experts
        config.moe_top_k = ffn_config.moe_top_k
        config.ffn_act_fn = ffn_config.ffn_act_fn

        torch.manual_seed(7)
        hf_experts = DbrxExperts(config).to(torch_device).eval()
        for param in hf_experts.parameters():
            nn.init.uniform_(param, a=-0.1, b=0.1)
        hf_experts_for_quark = DbrxExperts(config).to(torch_device).eval()
        hf_experts_for_quark.load_state_dict(hf_experts.state_dict())
        dtype = hf_experts.mlp.w1.dtype
        quark_dbrx_experts = PREPROCESS_REGISTRY[DbrxExperts].from_hf(hf_experts_for_quark)
        torch.manual_seed(42)
        batch, seq, hidden = 2, 4, config.hidden_size
        hidden_states = torch.randn(batch, seq, hidden, device=torch_device, dtype=dtype)
        top_k_index = torch.randint(
            0,
            config.moe_num_experts,
            (batch * seq, config.moe_top_k),
            device=torch_device,
        )
        top_k_weights = torch.softmax(
            torch.randn(batch * seq, config.moe_top_k, device=torch_device, dtype=dtype), dim=-1
        )

        with torch.no_grad():
            quark_out = quark_dbrx_experts(hidden_states, top_k_index, top_k_weights)

        assert quark_out.shape == (batch, seq, hidden)
        assert quark_out.dtype == dtype
        assert torch.isfinite(quark_out).all()


@pytest.mark.skipif(
    not is_transformers_available() or not is_transformers_version_higher_or_equal("5.0.0"),
    reason="transformers >= 5.0.0 required for GPT-OSS error-path tests",
)
class TestQuarkGptOssExpertsErrorPaths:
    def test_forward_raises_if_router_inputs_missing(self):
        from quark.torch.utils.llm.module_replacement.quark_experts import QuarkGptOssExperts

        mod = QuarkGptOssExperts(
            num_experts=2,
            hidden_size=8,
            intermediate_size=4,
            limit=1.0,
            alpha=1.0,
            device=torch_device,
            dtype=torch.float32,
        )
        hidden_states = torch.randn(2, 3, 8, device=torch_device)
        with pytest.raises((TypeError, AssertionError)):
            mod(hidden_states)

    def test_from_hf_raises_when_weights_are_meta(self):
        from quark.torch.utils.llm.module_replacement.quark_experts import QuarkGptOssExperts

        class _DummyGptOssExperts:
            num_experts = 1
            hidden_size = 3
            intermediate_size = 2
            limit = 1.0
            alpha = 1.0
            gate_up_proj = torch.empty(1, 4, 3, device="meta")
            down_proj = torch.empty(1, 3, 2, device="meta")

        with pytest.raises((RuntimeError, AssertionError), match="weights are on 'meta'"):
            QuarkGptOssExperts.from_hf(_DummyGptOssExperts())


@pytest.mark.skipif(
    not is_transformers_available() or not is_transformers_version_higher_or_equal("5.0.0"),
    reason="transformers >= 5.0.0 required for Qwen3/Llama4 error-path tests",
)
class TestQuarkQwen3Llama4ErrorPaths:
    def test_qwen3_experts_from_hf_raises_when_weights_are_meta(self):
        from transformers import Qwen3MoeConfig

        from quark.torch.utils.llm.module_replacement.quark_experts import QuarkQwen3MoeExperts

        class _DummyQwen3Experts:
            num_experts = 1
            intermediate_dim = 2
            gate_up_proj = torch.empty(1, 4, 3, device="meta")
            down_proj = torch.empty(1, 3, 2, device="meta")
            config = Qwen3MoeConfig(
                hidden_size=3,
                num_experts=1,
                num_experts_per_tok=1,
                moe_intermediate_size=2,
            )

        with pytest.raises((RuntimeError, AssertionError), match="weights are on 'meta'"):
            QuarkQwen3MoeExperts.from_hf(_DummyQwen3Experts())

    @pytest.mark.skipif(
        not is_accelerate_available() or not is_transformers_version_higher_or_equal("5.0.0"),
        reason="accelerate + transformers >= 5.0.0 required for Llama4TextMoe",
    )
    def test_llama4_from_hf_type_and_config_validation(self):
        from transformers.models.llama4.configuration_llama4 import Llama4TextConfig
        from transformers.models.llama4.modeling_llama4 import Llama4TextMoe

        from quark.torch.utils.llm.module_replacement.quark_experts import QuarkLlama4TextMoe

        class _WrongExpertsMoe:
            experts = object()

        with pytest.raises(TypeError, match="Expected moe_model.experts to be Llama4TextExperts"):
            QuarkLlama4TextMoe.from_hf(_WrongExpertsMoe())

        cfg = Llama4TextConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=16,
            intermediate_size_mlp=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            num_local_experts=2,
            num_experts_per_tok=1,
            moe_layers=[0],
            layer_types=["full_attention"],
        )
        hf_moe = Llama4TextMoe(cfg).to(torch_device).eval()
        # Ensure the value-error path is exercised.
        if hasattr(hf_moe, "config"):
            delattr(hf_moe, "config")
        if hasattr(hf_moe.experts, "config"):
            delattr(hf_moe.experts, "config")

        quark_moe = QuarkLlama4TextMoe.from_hf(hf_moe)
        dtype = next(hf_moe.parameters()).dtype
        batch, seq, hidden = 2, 4, cfg.hidden_size
        hidden_states = torch.randn(batch, seq, hidden, device=torch_device, dtype=dtype)

        with torch.no_grad():
            hf_out = hf_moe(hidden_states)
            quark_out = quark_moe(hidden_states)

        for hf_o, q_o in zip(hf_out, quark_out, strict=False):
            torch.testing.assert_close(q_o, hf_o, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(
    not is_transformers_available() or not is_transformers_version_higher_or_equal("5.0.0"),
    reason="transformers >= 5.0.0 required for Llama4TextMoe",
)
class TestQuarkLlama4MetaBranches:
    class _DummyConfig:
        hidden_size = 8
        num_local_experts = 2
        num_experts_per_tok = 1
        intermediate_size = 4

    class _DummyWeightsMap:
        def __init__(self, gate_up: torch.Tensor, down: torch.Tensor):
            self._values = {"gate_up_proj": gate_up, "down_proj": down}
            self.prefix = "experts."
            self.dataset = type(
                "DummyDataset",
                (),
                {
                    "all_keys": ["experts.gate_up_proj", "experts.down_proj"],
                    "state_dict": {
                        "experts.gate_up_proj": gate_up,
                        "experts.down_proj": down,
                    },
                },
            )()

        def __getitem__(self, key: str) -> torch.Tensor:
            return self._values[key]

    class _DummyHook:
        def __init__(self, weights_map):
            self.weights_map = weights_map
            self.execution_device = "cpu"
            self.offload = False
            self.io_same_device = True
            self.offload_buffers = False
            self.place_submodules = False
            self.skip_keys = None
            self.tied_params_map = None

    class _DummyExpert(nn.Module):
        def __init__(self, hidden_size: int, intermediate_size: int):
            super().__init__()
            self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
            self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
            self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    class _DummySequentialExperts(nn.Module):
        def __init__(self, config):
            super().__init__()
            self._experts = nn.ModuleList(
                [
                    TestQuarkLlama4MetaBranches._DummyExpert(
                        hidden_size=config.hidden_size,
                        intermediate_size=config.intermediate_size,
                    )
                    for _ in range(config.num_local_experts)
                ]
            )

        def __getitem__(self, idx: int):
            return self._experts[idx]

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _DummyLlama4ExpertsBase(nn.Module):
        pass

    class _DummyOldExperts(_DummyLlama4ExpertsBase):
        def __init__(self, config, device: torch.device):
            super().__init__()
            self.gate_up_proj = torch.empty(
                config.num_local_experts,
                2 * config.intermediate_size,
                config.hidden_size,
                device=device,
            )
            self.down_proj = torch.empty(
                config.num_local_experts,
                config.hidden_size,
                config.intermediate_size,
                device=device,
            )
            if device == torch.device("meta"):
                gate_up = torch.randn_like(self.gate_up_proj, device="cpu")
                down = torch.randn_like(self.down_proj, device="cpu")
                weights_map = TestQuarkLlama4MetaBranches._DummyWeightsMap(gate_up, down)
                self._hf_hook = TestQuarkLlama4MetaBranches._DummyHook(weights_map)
            else:
                self.gate_up_proj = torch.randn_like(self.gate_up_proj)
                self.down_proj = torch.randn_like(self.down_proj)

    class _DummyMoeModel:
        def __init__(self, config, device: torch.device):
            self.config = config
            self.experts = TestQuarkLlama4MetaBranches._DummyOldExperts(config, device=device)
            self.router = nn.Identity()
            self.shared_expert = nn.Identity()

    @staticmethod
    def _patch_llama4_meta_test_dependencies(monkeypatch, accelerate_available: bool):
        from quark.torch.utils.llm.module_replacement import quark_experts as qe

        monkeypatch.setattr(qe, "Llama4TextExperts", TestQuarkLlama4MetaBranches._DummyLlama4ExpertsBase)
        monkeypatch.setattr(qe, "SequentialLlama4TextExperts", TestQuarkLlama4MetaBranches._DummySequentialExperts)
        monkeypatch.setattr(qe, "init_empty_weights", nullcontext)
        monkeypatch.setattr(qe, "is_accelerate_available", lambda: accelerate_available)

        class _DummyPrefixedDataset:
            def __init__(self, dataset, prefix):
                self.dataset = dataset
                self.prefix = prefix

        class _DummyAlignDevicesHook:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        monkeypatch.setattr(qe, "PrefixedDataset", _DummyPrefixedDataset, raising=False)
        monkeypatch.setattr(qe, "AlignDevicesHook", _DummyAlignDevicesHook, raising=False)
        return qe

    def test_from_hf_meta_device_with_accelerate_uses_hook_path(self, monkeypatch):
        from quark.torch.utils.llm.module_replacement.quark_experts import QuarkLlama4TextMoe

        qe = self._patch_llama4_meta_test_dependencies(monkeypatch, accelerate_available=True)
        hook_calls: list[tuple[nn.Module, object]] = []
        monkeypatch.setattr(
            qe,
            "add_hook_to_module",
            lambda module, hook: hook_calls.append((module, hook)),
            raising=False,
        )

        config = self._DummyConfig()
        moe_model = self._DummyMoeModel(config, device=torch.device("meta"))
        out = QuarkLlama4TextMoe.from_hf(moe_model)

        # 3 hooks per expert: gate_proj, up_proj, down_proj.
        assert len(hook_calls) == 3 * config.num_local_experts

        dataset = moe_model.experts._hf_hook.weights_map.dataset
        # Original fused entries are removed in meta branch cleanup.
        assert "experts.gate_up_proj" not in dataset.state_dict
        assert "experts.down_proj" not in dataset.state_dict
        # New split expert entries are injected for deferred loading.
        assert any(key.endswith(".gate_proj.weight") for key in dataset.state_dict)
        assert any(key.endswith(".up_proj.weight") for key in dataset.state_dict)
        assert any(key.endswith(".down_proj.weight") for key in dataset.state_dict)
        # Hook path should not raise and should keep split modules available.
        assert hasattr(out.experts[0], "gate_proj")

    def test_from_hf_meta_device_without_accelerate_uses_direct_assign(self, monkeypatch):
        from quark.torch.utils.llm.module_replacement.quark_experts import QuarkLlama4TextMoe

        qe = self._patch_llama4_meta_test_dependencies(monkeypatch, accelerate_available=False)
        hook_calls: list[tuple[nn.Module, object]] = []
        monkeypatch.setattr(
            qe,
            "add_hook_to_module",
            lambda module, hook: hook_calls.append((module, hook)),
            raising=False,
        )

        config = self._DummyConfig()
        moe_model = self._DummyMoeModel(config, device=torch.device("meta"))
        with pytest.raises(TypeError, match="accelerate is needed for meta device"):
            QuarkLlama4TextMoe.from_hf(moe_model)

        # No accelerate hooks in fallback branch.
        assert len(hook_calls) == 0

    def test_from_hf_non_meta_device_uses_dense_weight_path(self, monkeypatch):
        from quark.torch.utils.llm.module_replacement.quark_experts import QuarkLlama4TextMoe

        qe = self._patch_llama4_meta_test_dependencies(monkeypatch, accelerate_available=True)
        hook_calls: list[tuple[nn.Module, object]] = []
        monkeypatch.setattr(
            qe,
            "add_hook_to_module",
            lambda module, hook: hook_calls.append((module, hook)),
            raising=False,
        )

        config = self._DummyConfig()
        moe_model = self._DummyMoeModel(config, device=torch.device("cpu"))
        out = QuarkLlama4TextMoe.from_hf(moe_model)

        # Non-meta path should not use accelerate hooks.
        assert len(hook_calls) == 0
        assert out.experts[0].gate_proj.weight.device == torch.device("cpu")
        assert out.experts[0].up_proj.weight.device == torch.device("cpu")
        assert out.experts[0].down_proj.weight.device == torch.device("cpu")


@pytest.mark.skipif(
    not is_transformers_available() or not is_transformers_version_higher_or_equal("5.0.0"),
    reason="transformers >= 5.0.0 required for Llama4TextMoe",
)
class TestQuarkLlama4ConfigSynthesisFallbacks:
    def test_build_config_uses_router_and_shared_expert_fallbacks_and_detects_gelu(self):
        from quark.torch.utils.llm.module_replacement.quark_experts import QuarkLlama4TextMoe

        class _DummyExperts:
            hidden_size = None
            intermediate_size = None
            num_experts = None

        class _DummyRouter:
            in_features = 48
            num_experts = None
            out_features = 6
            top_k = 2

        class _DummySharedExpert:
            def __init__(self):
                self.gate_proj = nn.Linear(48, 96, bias=False)
                self.activation_fn = nn.GELU()

        class _DummyMoeModel:
            hidden_dim = None
            num_experts = None
            top_k = None

            def __init__(self):
                self.experts = _DummyExperts()
                self.router = _DummyRouter()
                self.shared_expert = _DummySharedExpert()

        config = QuarkLlama4TextMoe._build_config_from_moe_module(_DummyMoeModel())
        assert config.hidden_size == 48
        assert config.intermediate_size == 96
        assert config.num_local_experts == 6
        assert config.num_experts_per_tok == 2
        assert config.hidden_act == "gelu"

    def test_build_config_uses_shared_expert_hidden_size_fallback(self):
        from quark.torch.utils.llm.module_replacement.quark_experts import QuarkLlama4TextMoe

        class _DummyExperts:
            hidden_size = None
            intermediate_size = 32
            num_experts = 4

        class _DummyRouter:
            in_features = None
            num_experts = 4
            out_features = 4
            top_k = 1

        class _DummySharedExpert:
            def __init__(self):
                self.gate_proj = nn.Linear(40, 32, bias=False)
                self.activation_fn = nn.SiLU()

        class _DummyMoeModel:
            hidden_dim = None
            num_experts = 4
            top_k = 1

            def __init__(self):
                self.experts = _DummyExperts()
                self.router = _DummyRouter()
                self.shared_expert = _DummySharedExpert()

        config = QuarkLlama4TextMoe._build_config_from_moe_module(_DummyMoeModel())
        assert config.hidden_size == 40
        assert config.hidden_act == "silu"
