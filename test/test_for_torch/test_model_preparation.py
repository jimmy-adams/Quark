"""
Simple test for model loading using get_model() function.
"""

import os
import sys
from types import SimpleNamespace

import pytest
import torch

# Add the examples directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../examples/torch/language_modeling")))

from quark.common.utils.import_utils import is_transformers_version_higher_or_equal
from quark.torch.utils.llm import get_model
from quark.torch.utils.llm import model_preparation as model_preparation_module


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(
    not is_transformers_version_higher_or_equal("5.2.0"),
    reason="Qwen3.5 model_type=qwen3_5 requires transformers >= 5.2.0",
)
def test_get_model_qwen35_0_8b():
    """Test loading Qwen/Qwen3.5-0.8B model using get_model()."""
    model_id = "Qwen/Qwen3.5-0.8B"

    # Load model with default parameters
    model, model_dtype = get_model(
        ckpt_path=model_id,
        data_type="auto",
        device="cuda",
        multi_gpu=False,
        multi_device=False,
        attn_implementation="eager",
        trust_remote_code=True,
    )

    # Verify model is loaded correctly
    assert model is not None, "Model should not be None"
    assert isinstance(model, torch.nn.Module), "Model should be a torch.nn.Module"

    # Verify model is in eval mode
    assert not model.training, "Model should be in eval mode"

    # Verify model dtype
    assert model_dtype in [torch.float16, torch.bfloat16, torch.float32], f"Unexpected dtype: {model_dtype}"

    # Verify model config
    assert hasattr(model, "config"), "Model should have a config attribute"
    assert model.config._name_or_path == model_id, "Model config should have correct _name_or_path"

    # Verify model has parameters
    num_params = sum(p.numel() for p in model.parameters())
    assert num_params > 0, "Model should have parameters"

    print(f"✓ Successfully loaded {model_id}")
    print(f"  - Model type: {model.config.model_type}")
    print(f"  - Dtype: {model_dtype}")
    print(f"  - Parameters: {num_params:,}")
    print(f"  - Device: {next(model.parameters()).device}")


if __name__ == "__main__":
    print("Running Qwen/Qwen3.5-0.8B model loading tests...\n")

    if torch.cuda.is_available():
        try:
            test_get_model_qwen35_0_8b()
            print("\n✓ All tests passed!")
        except Exception as e:
            print(f"\n✗ Test failed: {e}")
            raise
    else:
        print("⚠ CUDA not available, skipping tests")


def test_get_model_minimax_m3_vl_uses_image_text_loader(monkeypatch):
    """Test MiniMax-M3-VL is loaded through AutoModelForImageTextToText."""
    ckpt_path = "MiniMaxAI/MiniMax-M3-VL"
    config = SimpleNamespace(model_type="minimax_m3_vl")
    calls = {}

    class DummyAutoConfig:
        """Dummy AutoConfig class for testing purposes."""

        @staticmethod
        def from_pretrained(path, **kwargs):
            """Mock from_pretrained method that records calls.
            Args:
                path: Path to the model checkpoint.
                **kwargs: Additional keyword arguments.
            Returns:
                SimpleNamespace: A config object with model_type attribute.
            """
            calls["config"] = {"path": path, **kwargs}
            return config

    class DummyModel(torch.nn.Module):
        """Dummy model for testing purposes.
        This is a minimal torch.nn.Module implementation used for testing
        model loading functionality without requiring actual model weights.
        """

        def __init__(self):
            """Initialize the DummyModel.
            Creates a minimal model with a simple config, a single weight parameter,
            and initializes registered_auto_class to None.
            """
            super().__init__()
            self.config = SimpleNamespace(_name_or_path="")
            self.weight = torch.nn.Parameter(torch.ones(1, dtype=torch.float32))
            self.registered_auto_class = None

        def register_for_auto_class(self, auto_class):
            """Register the model for auto class.
            Args:
                auto_class: The auto class to register the model with.
            """
            self.registered_auto_class = auto_class

    class DummyImageTextLoader:
        """Dummy class to mock AutoModelForImageTextToText loader for testing."""

        @staticmethod
        def from_pretrained(path, **kwargs):
            """
            Mock the from_pretrained method to capture call arguments.
            Args:
                path: The model checkpoint path.
                **kwargs: Additional keyword arguments passed to the loader.
            Returns:
                DummyModel: A dummy model instance for testing.
            """
            calls["image_text_loader"] = {"path": path, **kwargs}
            return DummyModel()

    monkeypatch.setattr(model_preparation_module, "AutoConfig", DummyAutoConfig)
    monkeypatch.setattr(model_preparation_module, "AutoModelForImageTextToText", DummyImageTextLoader)
    monkeypatch.setattr(model_preparation_module, "_is_compressed_tensors_model", lambda _: False)
    monkeypatch.setattr(model_preparation_module, "_set_hf_loader_workers", lambda _: "saved-workers")
    monkeypatch.setattr(
        model_preparation_module,
        "_restore_hf_loader_workers",
        lambda saved: calls.setdefault("restored", saved),
    )

    model, model_dtype = get_model(
        ckpt_path=ckpt_path,
        data_type="float32",
        device="cpu",
        multi_gpu=False,
        multi_device=False,
        attn_implementation="eager",
        trust_remote_code=True,
    )

    assert calls["config"] == {
        "path": ckpt_path,
        "trust_remote_code": True,
        "attn_implementation": "eager",
    }
    assert calls["image_text_loader"] == {
        "path": ckpt_path,
        "device_map": "cpu",
        "torch_dtype": torch.float32,
        "max_memory": None,
        "trust_remote_code": True,
        "attn_implementation": "eager",
    }
    assert calls["restored"] == "saved-workers"
    assert model.config._name_or_path == ckpt_path
    assert model.registered_auto_class is None
    assert not model.training
    assert model_dtype is torch.float32


def test_get_model_compressed_tensors_restores_fp32_params_when_auto(monkeypatch):
    """
    The compressed-tensors loading branch (used by e.g. Kimi-K2.5) returns early, before the
    generic `AutoModelForCausalLM.from_pretrained` path's `_restore_fp32_params_from_source` call.
    `get_model` must also invoke it in this branch when `data_type="auto"`, otherwise fp32
    parameters downcast during compressed-tensors loading (e.g. `e_score_correction_bias`) are
    never restored.
    """
    ckpt_path = "moonshotai/Kimi-K2.5"
    config = SimpleNamespace(model_type="kimi_k25")
    calls = {}

    class DummyAutoConfig:
        @staticmethod
        def from_pretrained(path, **kwargs):
            return config

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(_name_or_path="")
            self.weight = torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16))

    def dummy_load_from_compressed_tensors(**kwargs):
        calls["load_from_compressed_tensors"] = kwargs
        return DummyModel()

    monkeypatch.setattr(model_preparation_module, "AutoConfig", DummyAutoConfig)
    monkeypatch.setattr(model_preparation_module, "_is_compressed_tensors_model", lambda _: True)
    monkeypatch.setattr(model_preparation_module, "_load_from_compressed_tensors", dummy_load_from_compressed_tensors)
    monkeypatch.setattr(
        model_preparation_module,
        "_restore_fp32_params_from_source",
        lambda model, path: calls.setdefault("restore_fp32_params", (model, path)),
    )

    model, model_dtype = get_model(
        ckpt_path=ckpt_path,
        data_type="auto",
        device="cpu",
        multi_gpu=False,
        multi_device=False,
        attn_implementation="eager",
        trust_remote_code=True,
    )

    assert "restore_fp32_params" in calls, (
        "_restore_fp32_params_from_source must be called for the compressed-tensors branch"
    )
    assert calls["restore_fp32_params"] == (model, ckpt_path)
    assert model_dtype is None


def test_get_model_compressed_tensors_skips_restore_fp32_params_when_not_auto(monkeypatch):
    """When data_type is not "auto", the compressed-tensors branch must not attempt to restore fp32 params."""
    ckpt_path = "moonshotai/Kimi-K2.5"
    config = SimpleNamespace(model_type="kimi_k25")
    calls = {}

    class DummyAutoConfig:
        @staticmethod
        def from_pretrained(path, **kwargs):
            return config

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(_name_or_path="")
            self.weight = torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16))

    monkeypatch.setattr(model_preparation_module, "AutoConfig", DummyAutoConfig)
    monkeypatch.setattr(model_preparation_module, "_is_compressed_tensors_model", lambda _: True)
    monkeypatch.setattr(model_preparation_module, "_load_from_compressed_tensors", lambda **kwargs: DummyModel())
    monkeypatch.setattr(
        model_preparation_module,
        "_restore_fp32_params_from_source",
        lambda model, path: calls.setdefault("restore_fp32_params", (model, path)),
    )

    get_model(
        ckpt_path=ckpt_path,
        data_type="bfloat16",
        device="cpu",
        multi_gpu=False,
        multi_device=False,
        attn_implementation="eager",
        trust_remote_code=True,
    )

    assert "restore_fp32_params" not in calls
