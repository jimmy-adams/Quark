# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import importlib
import logging
import textwrap
from contextlib import suppress
from pathlib import Path
from typing import Any

import yaml

import ryzenai_onnx_utils.strategy_builder as strategy_builder

from . import VitMode, VitModel

_logger = logging.getLogger(__name__)


class VitModelBase:
    """Base strategy builder for VIT (vision) models. Produces partition strategy YAML."""

    model_type: VitModel | None = None
    op_namespaces = "hybrid"
    default_xclbins = "/xclbin/stx/llama2_mladf_2x4x4_v2_vision.xclbin"
    default_mladf_version = "v2"

    def __init__(self, args: Any, vit_mode: VitMode):
        self.args = args
        self.vit_mode = vit_mode
        self.base_strategy = self._get_empty_strategy()
        self.pass_builder = strategy_builder.PassBuilder()

    def save(self, output_strategy_path: Path) -> None:
        self._build_passes()
        self._set_attributes()
        self.base_strategy["passes"] = self.pass_builder.finalize()
        # Ensure only YAML-safe types (no Path etc.) so load_strategy(safe_load) works
        strategy_to_dump = self._strategy_for_yaml(self.base_strategy)

        with open(output_strategy_path, "w") as f:
            yaml.dump(strategy_to_dump, f)

    @staticmethod
    def _strategy_for_yaml(obj: Any) -> Any:
        """Convert Path and other non-YAML-safe types to str/dict/list so safe_load can read the file."""
        if isinstance(obj, Path):
            return str(obj)
        if isinstance(obj, dict):
            return {k: VitModelBase._strategy_for_yaml(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [VitModelBase._strategy_for_yaml(v) for v in obj]
        return obj

    def _build_passes(self) -> None:
        """Build pass list from composition steps. Override in subclasses for model-specific order."""
        self.pass_builder.add_step(self._path("vision_partition"))
        self.pass_builder.add_step(self._path("simplify"))
        self.pass_builder.add_step(self._path("dd_vision"))

    def _set_attributes(self) -> None:
        self._set_attribute("domains", "com.ryzenai")
        self._set_attribute("xclbins", getattr(self.args, "xclbins", None) or self.default_xclbins)
        self._set_attribute("mladf_version", getattr(self.args, "mladf_version", None) or self.default_mladf_version)
        self._set_attribute("model_type", "LLM_VISION")
        self._set_attribute("op_namespaces", self.op_namespaces)

    def _get_attribute(self, key: str) -> Any:
        return self.base_strategy.setdefault("attributes", {}).get(key)

    def _set_attribute(self, key: str, value: Any) -> None:
        self.base_strategy.setdefault("attributes", {})[key] = value

    @classmethod
    def matches(cls, _input_path: str) -> bool:
        return False

    @staticmethod
    def _get_empty_strategy() -> dict[str, Any]:
        return {"passes": [], "attributes": {}}

    @staticmethod
    def _path(key: str) -> Path:
        return Path(f"composition/vit/{key}.yaml")

    @staticmethod
    def _common_path(key: str) -> Path:
        return Path(f"composition/common/{key}.yaml")


CUSTOM_MODELS: dict[VitModel, type[VitModelBase]] = {}


def register_models() -> None:
    global CUSTOM_MODELS
    file_path = Path(__file__)
    models_dir = file_path.parent / "models"
    if models_dir.exists():
        for path in models_dir.rglob("*.py"):
            if path.stem.startswith("_"):
                continue
            rel = path.relative_to(file_path.parent)
            mod_path = rel.as_posix().replace("/", ".").replace(".py", "")
            importlib.import_module(f"ryzenai_onnx_utils.strategy_builder.vit.{mod_path}")
    try:
        model_mod = importlib.import_module("ryzenai_onnx_utils.strategy_builder.vit.models")
        CUSTOM_MODELS.update(getattr(model_mod, "REGISTRY", {}))
    except ImportError:
        pass


def _infer_model_type(input_path: Path) -> VitModel | None:
    """Infer VIT model type from input path. Returns None if no custom model matches."""
    if not CUSTOM_MODELS:
        return None
    input_path_str = input_path.as_posix().lower()
    for model_type, model_class in CUSTOM_MODELS.items():
        if model_class.matches(input_path_str):
            return model_type
    return None


def _confirm_model_type(model_type: VitModel, force: bool) -> VitModel:
    """Prompt user to confirm or override inferred model type unless force is True."""
    if force:
        return model_type
    available_models = {m.value for m in VitModel if m != VitModel.AUTO}
    prompt = textwrap.dedent(f"""
        Inferring VIT model type as {model_type}.
        Available model types are: {", ".join(sorted(available_models))}.
        Press Enter to confirm or specify a different model type: """)
    response = input(prompt).strip().lower()
    if response:
        while response not in available_models:
            response = input("Invalid model type. Please specify one of the available models: ").strip().lower()
        model_type = VitModel(response)
    return model_type


def get_builder(args: Any, vit_mode: VitMode) -> VitModelBase:
    """Return a strategy builder for the given args and mode. Infers model type from args.input_model if AUTO."""
    if not CUSTOM_MODELS:
        register_models()
    model_type: VitModel | None = getattr(args, "model_type", VitModel.AUTO)
    if model_type == VitModel.AUTO:
        inferred = _infer_model_type(Path(args.input_model))
        if inferred is not None:
            model_type = _confirm_model_type(inferred, getattr(args, "force", False))
            with suppress(AttributeError, TypeError):
                args.model_type = model_type
            _logger.info("Inferred VIT model type as %s", model_type)
        else:
            model_type = None
    if model_type is not None and model_type in CUSTOM_MODELS:
        return CUSTOM_MODELS[model_type](args, vit_mode)
    supported = ", ".join(sorted(m.value for m in CUSTOM_MODELS))
    raise ValueError(
        f"Unsupported or unknown VIT model type: {model_type!r}. "
        f"Supported model types are: {supported or 'none registered'}."
    )
