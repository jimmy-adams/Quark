#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Test that preprocess_for_quantization works correctly."""

import os

import pytest
import torch.nn as nn

from quark.common.utils.import_utils import (
    is_transformers_available,
    is_transformers_version_higher_or_equal,
)
from quark.torch.utils.llm import preprocess_for_quantization
from quark.torch.utils.llm.module_replacement import QuarkQwen3MoeExperts, QuarkQwen3MoeTopKRouter
from quark.torch.utils.llm.module_replacement.preprocess_registry import PREPROCESS_REGISTRY


@pytest.mark.skipif(
    not is_transformers_available() or not is_transformers_version_higher_or_equal("5.0.0"),
    reason="transformers >= 5.0.0 required for Qwen3Moe",
)
class TestPreprocessForQuantization:
    """Test that preprocess_for_quantization works correctly."""

    def test_qwen3_moe(self):
        from transformers import AutoConfig, AutoModelForCausalLM

        config_path = os.path.join(os.path.dirname(__file__), "configs", "moe_model", "qwen3")
        config = AutoConfig.from_pretrained(config_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_config(config=config)
        preprocess_for_quantization(model, moe_quant=True)

        found_module_replacement = False
        for _, module in model.named_modules():
            if isinstance(module, QuarkQwen3MoeTopKRouter | QuarkQwen3MoeExperts):
                found_module_replacement = True
                break
        assert found_module_replacement, "Qwen3MoeTopKRouter or Qwen3MoeExperts not found in model"

    def test_moe_quant_skips_when_model_has_no_config(self):
        from transformers import Qwen3MoeConfig
        from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeTopKRouter

        class ModelWithoutConfig(nn.Module):
            def __init__(self):
                super().__init__()
                self.router = Qwen3MoeTopKRouter(Qwen3MoeConfig(hidden_size=8, num_experts=4, num_experts_per_tok=2))

        model = ModelWithoutConfig()
        preprocess_for_quantization(model, moe_quant=True)
        assert isinstance(model.router, Qwen3MoeTopKRouter)

    def test_moe_quant_raises_when_registered_replacement_fails(self):
        class DummyConfig:
            model_type = "qwen3_moe"

        class DummyHFModule(nn.Module):
            pass

        class DummyContainerModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = DummyConfig()
                self.block = DummyHFModule()

        class BrokenReplacement(nn.Module):
            @classmethod
            def from_hf(cls, module):  # noqa: ARG003
                raise RuntimeError("intentional preprocess failure")

        model = DummyContainerModel()
        PREPROCESS_REGISTRY[DummyHFModule] = BrokenReplacement
        try:
            with pytest.raises(RuntimeError, match="intentional preprocess failure"):
                preprocess_for_quantization(model, moe_quant=True)
        finally:
            PREPROCESS_REGISTRY.pop(DummyHFModule, None)


if __name__ == "__main__":
    test = TestPreprocessForQuantization()
    test.test_qwen3_moe()
