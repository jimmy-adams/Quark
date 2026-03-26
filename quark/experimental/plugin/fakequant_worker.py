#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Quark fakequant worker for vLLM."""

import dataclasses
import fnmatch
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, cast

import torch
from transformers import AutoTokenizer
from vllm.config import set_current_vllm_config
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput
from vllm.v1.worker.gpu_worker import Worker as BaseWorker

from quark.common.utils.log import ScreenLogger  # type: ignore[import-not-found]
from quark.experimental.plugin.vllm_plugin import (
    VLLM_MOE_EXPERTS_PATTERN,
    adapt_kv_cache_pattern_for_vllm,
    adapt_layer_patterns_for_vllm,
    calibrate_moe_weight_params,
    get_current_vllm_config_or_none,
    register_vllm_quantization_plugins,
)
from quark.torch import LLMTemplate, ModelQuantizer
from quark.torch.quantization.config import config as quant_config_module
from quark.torch.quantization.config.config import DataTypeSpec, QConfig, QLayerConfig
from quark.torch.quantization.model_transformation import LAYER_TO_QUANT_LAYER_MAP
from quark.torch.quantization.nn.modules.mixin import QuantMixin
from quark.torch.quantization.tensor_quantize import FakeQuantizeBase
from quark.torch.utils.llm.data_preparation import get_calib_dataloader

logger = ScreenLogger(__name__)


@contextmanager
def disable_compilation(model: torch.nn.Module) -> Any:
    do_not_compile = True
    if hasattr(model, "model"):
        do_not_compile = model.model.do_not_compile
        model.model.do_not_compile = True
    elif hasattr(model, "language_model"):
        do_not_compile = model.language_model.model.do_not_compile
        model.language_model.model.do_not_compile = True
    else:
        raise ValueError("Model does not have a model or language_model attribute")

    try:
        yield
    finally:
        if hasattr(model, "model"):
            model.model.do_not_compile = do_not_compile
        elif hasattr(model, "language_model"):
            model.language_model.model.do_not_compile = do_not_compile


quant_config: dict[str, Any] = {
    "dataset": os.environ.get("QUANT_DATASET", "cnn_dailymail"),
    "calib_size": int(os.environ.get("QUANT_CALIB_SIZE", 512)),
    "quant_cfg": os.environ.get("QUANT_CFG", None),
}


def _create_new_data_cls(data_cls: Any, **kwargs: Any) -> Any:
    """vLLM's low-level API changes frequently. This function creates a class with parameters
    compatible with the different vLLM versions."""
    valid_params = {field.name for field in dataclasses.fields(data_cls)}
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in valid_params}
    return data_cls(**filtered_kwargs)


def _extract_model_type(model_runner: Any, env_override: str | None) -> str | None:
    if env_override:
        return env_override
    model_config = getattr(model_runner, "model_config", None)
    if model_config is None:
        return None
    model_type = getattr(model_config, "model_type", None)
    if model_type:
        return model_type
    hf_config = getattr(model_config, "hf_config", None)
    if hf_config is None:
        return None
    if getattr(hf_config, "model_type", None):
        return hf_config.model_type
    architectures = getattr(hf_config, "architectures", None) or []
    return architectures[0] if architectures else None


def _dtype_to_class_name(dtype: str) -> str:
    """Convert dtype string to class name format (e.g., 'fp8_e4m3' -> 'FP8E4M3')."""
    # Handle special cases
    dtype_map = {
        "fp8_e4m3": "FP8E4M3",
        "fp8_e5m2": "FP8E5M2",
        "fp6_e3m2": "FP6E3M2",
        "fp6_e2m3": "FP6E2M3",
        "float16": "Float16",
        "bfloat16": "Bfloat16",
        "bfp16": "BFP16",
        "fp4": "FP4",
        "mx6": "MX6",
        "mx9": "MX9",
        "mx": "OCP_MX",  # Special case
    }

    if dtype in dtype_map:
        return dtype_map[dtype]

    # General case: capitalize first letter, convert to camelCase
    parts = dtype.split("_")
    return "".join(part.capitalize() for part in parts)


def _qscheme_to_class_suffix(qscheme: str) -> str:
    """Convert qscheme string to class suffix (e.g., 'per_tensor' -> 'PerTensor')."""
    qscheme_map = {
        "per_tensor": "PerTensor",
        "per_channel": "PerChannel",
        "per_group": "PerGroup",
    }
    return qscheme_map.get(qscheme.lower(), "PerTensor")


def _get_spec_class(dtype: str, qscheme: str) -> type[DataTypeSpec] | None:
    """Dynamically get the appropriate DataTypeSpec class."""
    dtype_class_name = _dtype_to_class_name(dtype)
    qscheme_suffix = _qscheme_to_class_suffix(qscheme)

    # Try to find the Spec class
    spec_class_name = f"{dtype_class_name}{qscheme_suffix}Spec"

    # Special cases: some dtypes don't have PerTensor/PerChannel/PerGroup variants
    if qscheme == "per_tensor" and spec_class_name not in dir(quant_config_module):
        # Try without suffix (e.g., Float16Spec, Bfloat16Spec)
        simple_class_name = f"{dtype_class_name}Spec"
        if simple_class_name in dir(quant_config_module):
            spec_class_name = simple_class_name
        else:
            return None

    if spec_class_name not in dir(quant_config_module):
        return None

    spec_class = getattr(quant_config_module, spec_class_name)
    if not issubclass(spec_class, DataTypeSpec):
        return None

    return spec_class


def _extract_observer_method(observer_cls_name: str) -> str | None:
    """Extract observer_method from observer_cls name."""
    if "PerTensor" in observer_cls_name:
        if "MinMax" in observer_cls_name:
            return "min_max"
        elif "Histogram" in observer_cls_name:
            return "histogram"
        elif "MSE" in observer_cls_name:
            return "MSE"
        elif "Percentile" in observer_cls_name:
            return "percentile"
    return None


def _create_spec_instance(spec_class: type, tensor_config: dict[str, Any]) -> Any:
    """Create an instance of the Spec class from tensor_config."""
    from dataclasses import fields

    # Get all field names from the Spec class
    spec_fields = {field.name for field in fields(spec_class)}

    # Prepare kwargs based on available fields
    kwargs: dict[str, Any] = {}

    # Common fields
    if "is_dynamic" in spec_fields:
        kwargs["is_dynamic"] = tensor_config.get("is_dynamic", False)

    if "observer_method" in spec_fields:
        observer_cls_name = tensor_config.get("observer_cls", "")
        kwargs["observer_method"] = _extract_observer_method(observer_cls_name) or "min_max"

    if "scale_type" in spec_fields:
        kwargs["scale_type"] = tensor_config.get("scale_type")

    if "symmetric" in spec_fields:
        kwargs["symmetric"] = tensor_config.get("symmetric", True)

    if "round_method" in spec_fields:
        kwargs["round_method"] = tensor_config.get("round_method", "half_even")

    if "ch_axis" in spec_fields:
        # Default ch_axis based on spec type
        default_ch_axis = 0 if "PerChannel" in spec_class.__name__ else -1
        kwargs["ch_axis"] = tensor_config.get("ch_axis", default_ch_axis)

    if "group_size" in spec_fields:
        group_size = tensor_config.get("group_size")
        if group_size is None:
            raise ValueError("group_size is required for per_group quantization")
        kwargs["group_size"] = group_size

    # Special case: block_size (used by MX6Spec, MX9Spec)
    if "block_size" in spec_fields:
        block_size = tensor_config.get("block_size") or tensor_config.get("group_size")
        if block_size is None:
            raise ValueError("block_size (or group_size) is required")
        kwargs["block_size"] = block_size

    if "scale_format" in spec_fields:
        kwargs["scale_format"] = tensor_config.get("scale_format", "float32")

    if "scale_calculation_mode" in spec_fields:
        kwargs["scale_calculation_mode"] = tensor_config.get("scale_calculation_mode", "even")

    return spec_class(**kwargs)


def _convert_tensor_config_to_spec(tensor_config: dict[str, Any]) -> Any:
    """Convert a tensor config dict to QTensorConfig using DataTypeSpec classes."""
    dtype = tensor_config.get("dtype", "").lower()
    qscheme = tensor_config.get("qscheme", "per_tensor").lower()

    if not dtype:
        raise ValueError("dtype is required in tensor config")

    # Try to find the appropriate Spec class
    spec_class = _get_spec_class(dtype, qscheme)

    if spec_class is None:
        raise ValueError(
            f"No DataTypeSpec class found for dtype='{dtype}' and qscheme='{qscheme}'. "
            "Falling back to QConfig.from_dict."
        )

    # Create Spec instance and convert to QTensorConfig
    spec = _create_spec_instance(spec_class, tensor_config)
    return spec.to_quantization_spec()


def _convert_optional_tensor_config_to_spec(config: Any) -> Any:
    """Convert optional tensor config (None, dict, or list of dicts) to QTensorConfig/s.
    Uses _convert_tensor_config_to_spec for each dict, aligned with input_tensors/weight path.
    """
    if config is None:
        return None
    if isinstance(config, list):
        return [_convert_tensor_config_to_spec(c) for c in config]
    return _convert_tensor_config_to_spec(config)


def _convert_json_to_spec_based_config(config_dict: dict[str, Any]) -> QConfig:
    """Convert JSON config dict to QConfig using DataTypeSpec classes."""
    global_quant_config_dict = config_dict.get("global_quant_config", {})

    # Convert input_tensors and weight configs
    input_tensors = None
    if "input_tensors" in global_quant_config_dict:
        input_tensors = _convert_tensor_config_to_spec(global_quant_config_dict["input_tensors"])

    weight = None
    if "weight" in global_quant_config_dict:
        weight = _convert_tensor_config_to_spec(global_quant_config_dict["weight"])

    # Create QLayerConfig
    global_quant_config = QLayerConfig(
        input_tensors=input_tensors,
        weight=weight,
    )

    # Handle layer_quant_config if present
    layer_quant_config = {}
    if "layer_quant_config" in config_dict and config_dict["layer_quant_config"]:
        for layer_name, layer_config_dict in config_dict["layer_quant_config"].items():
            layer_input_tensors = None
            layer_weight = None
            if "input_tensors" in layer_config_dict:
                layer_input_tensors = _convert_tensor_config_to_spec(layer_config_dict["input_tensors"])
            if "weight" in layer_config_dict:
                layer_weight = _convert_tensor_config_to_spec(layer_config_dict["weight"])
            layer_quant_config[layer_name] = QLayerConfig(
                input_tensors=layer_input_tensors,
                weight=layer_weight,
            )

    # Handle kv_cache_quant_config (use same Spec-based conversion as input_tensors/weight)
    kv_cache_quant_config = {}
    if "kv_cache_quant_config" in config_dict and config_dict["kv_cache_quant_config"]:
        for kv_name, kv_config_dict in config_dict["kv_cache_quant_config"].items():
            kv_input = _convert_optional_tensor_config_to_spec(kv_config_dict.get("input_tensors"))
            kv_output = _convert_optional_tensor_config_to_spec(kv_config_dict.get("output_tensors"))
            kv_weight = _convert_optional_tensor_config_to_spec(kv_config_dict.get("weight"))
            kv_bias = _convert_optional_tensor_config_to_spec(kv_config_dict.get("bias"))
            kv_cache_quant_config[kv_name] = QLayerConfig(
                input_tensors=kv_input,
                output_tensors=kv_output,
                weight=kv_weight,
                bias=kv_bias,
            )

    # Create QConfig
    exclude = config_dict.get("exclude", [])

    return QConfig(
        global_quant_config=global_quant_config,
        layer_quant_config=layer_quant_config,
        kv_cache_quant_config=kv_cache_quant_config,
        exclude=exclude,
    )


def _should_use_kv_cache_fp8() -> bool:
    """Check if vLLM is started with --kv-cache-dtype fp8."""
    if get_current_vllm_config_or_none is None:
        return False
    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        return False
    cache_dtype = getattr(getattr(vllm_config, "cache_config", None), "cache_dtype", "auto")
    return str(cache_dtype).startswith("fp8")


def _load_quark_config(model_runner: Any) -> QConfig | None:
    quant_cfg_value = quant_config["quant_cfg"]
    if not quant_cfg_value:
        logger.info("[QUARK] QUANT_CFG is not set, quantization is disabled.")
        return None

    # Determine kv_cache_scheme: env override, or auto-detect from vLLM --kv-cache-dtype fp8
    kv_cache_scheme = quant_config.get("kv_cache_quant_config")
    if kv_cache_scheme is None and _should_use_kv_cache_fp8():
        kv_cache_scheme = "fp8"
        logger.info("[QUARK] vLLM --kv-cache-dtype fp8 detected, setting kv_cache_quant_config for KV scale extraction")

    if os.path.isfile(quant_cfg_value):
        logger.info("[QUARK] Loading QConfig from file: %s", quant_cfg_value)
        with open(quant_cfg_value, encoding="utf-8") as f:
            config_dict = json.load(f)

        # Try to use Spec-based conversion first, fall back to from_dict if it fails
        try:
            config = _convert_json_to_spec_based_config(config_dict)
        except (ValueError, KeyError) as e:
            logger.info(
                "[QUARK] Failed to convert config using Spec classes: %s. Falling back to QConfig.from_dict.",
                e,
            )
            config = QConfig.from_dict(config_dict)

        # When kv_cache_scheme is fp8, merge kv_cache_quant_config into layer_quant_config
        # so ConfigVerifier sees output_tensors (fp8) and uses full calibration (with forward)
        if kv_cache_scheme == "fp8" and config.kv_cache_quant_config:
            for pattern, kv_cfg in config.kv_cache_quant_config.items():
                config.layer_quant_config[pattern] = kv_cfg
            logger.info("[QUARK] Merged kv_cache_quant_config into layer_quant_config for full calibration")
        return config

    model_type = _extract_model_type(model_runner, quant_config.get("quant_model_type"))
    if not model_type:
        raise ValueError(
            "Unable to determine model_type from vLLM config. "
            "Set QUANT_MODEL_TYPE or provide QUANT_CFG as a JSON config file."
        )

    logger.info("[QUARK] Using template '%s' with scheme '%s'.", model_type, quant_cfg_value)
    template = LLMTemplate.get(model_type)
    config = template.get_config(
        scheme=quant_cfg_value,
        kv_cache_scheme=kv_cache_scheme,
    )
    # When kv_cache_scheme is fp8, merge kv_cache_quant_config into layer_quant_config
    if kv_cache_scheme == "fp8" and config.kv_cache_quant_config:
        for pattern, kv_cfg in config.kv_cache_quant_config.items():
            config.layer_quant_config[pattern] = kv_cfg
        logger.info("[QUARK] Merged kv_cache_quant_config into layer_quant_config for full calibration")
    return config


def _pattern_matches_any(patterns: list[str], names: list[str]) -> bool:
    return any(fnmatch.fnmatch(name, pattern) for pattern in patterns for name in names)


def _adapt_config_for_vllm(model: torch.nn.Module, config: QConfig) -> None:
    named_modules = dict(model.named_modules(remove_duplicate=False))
    logger.info("[QUARK] LAYER_TO_QUANT_LAYER_MAP size: %s", len(LAYER_TO_QUANT_LAYER_MAP))
    layer_names = [name for name, module in named_modules.items() if type(module) in LAYER_TO_QUANT_LAYER_MAP]
    if not layer_names:
        sample_types = []
        for _, module in named_modules.items():
            module_type = type(module).__name__
            if module_type not in sample_types:
                sample_types.append(module_type)
            if len(sample_types) >= 10:
                break
        logger.info("[QUARK] No quantizable vLLM layers found in model.")
        logger.info("[QUARK] Sample module types: %s", sample_types)
        return

    # kv_cache_quant_config: Quark HF style（*k_proj, *v_proj）-> vLLM attention（*self_attn*）
    if config.kv_cache_quant_config:
        kv_updated = dict(config.kv_cache_quant_config)
        for pattern, kv_cfg in config.kv_cache_quant_config.items():
            vllm_pattern = adapt_kv_cache_pattern_for_vllm(pattern)
            if vllm_pattern is not None and vllm_pattern not in kv_updated:
                kv_updated[vllm_pattern] = kv_cfg
        orig_count = len(config.kv_cache_quant_config)
        if len(kv_updated) > orig_count:
            config.kv_cache_quant_config = kv_updated
            logger.info(
                "[QUARK] Added vLLM kv_cache patterns: *k_proj/*v_proj -> *qkv_proj",
            )

    # layer_quant_config: HF proj -> vLLM merged proj
    patterns = list(config.layer_quant_config.keys())
    if patterns and _pattern_matches_any(patterns, layer_names):
        logger.info(
            "[QUARK] Layer patterns matched vLLM modules. Example pattern=%s, example layer=%s",
            patterns[0],
            layer_names[0],
        )
        return

    logger.info(
        "[QUARK] No layer patterns matched (before vLLM adapt). patterns=%s, example layers=%s",
        patterns[:5] or ["(empty, will add *experts* for MoE)"],
        layer_names[:5],
    )

    vllm_patterns_added = 0
    updated = dict(config.layer_quant_config)
    for pattern, qlayer in config.layer_quant_config.items():
        # Unified: linear and MoE use same logic - one HF pattern may map to multiple vLLM patterns
        for vllm_pattern in adapt_layer_patterns_for_vllm(pattern):
            if vllm_pattern not in updated:
                updated[vllm_pattern] = qlayer
                vllm_patterns_added += 1

    # When layer_quant_config is empty (only global_quant_config), add *experts* so MoE gets config
    if VLLM_MOE_EXPERTS_PATTERN not in updated and config.global_quant_config is not None:
        updated[VLLM_MOE_EXPERTS_PATTERN] = cast(QLayerConfig, config.global_quant_config)
        vllm_patterns_added += 1

    if vllm_patterns_added > 0:
        moe_has_config = VLLM_MOE_EXPERTS_PATTERN in updated
        logger.info(
            "[QUARK] Added %s vLLM layer patterns (MoE *experts*=%s). Final patterns: %s",
            vllm_patterns_added,
            "yes" if moe_has_config else "no",
            list(updated.keys())[:8],
        )
        config.layer_quant_config = updated

    if not _pattern_matches_any(list(config.layer_quant_config.keys()), layer_names):
        logger.warning(
            "[QUARK] Still no matching patterns after adaptation. First layers: %s",
            layer_names[:10],
        )


class VLLMModelQuantizer(ModelQuantizer):
    """ModelQuantizer subclass that extends _calibrate_all_params to support MoE _w13_weight_quantizer / _w2_weight_quantizer calibration.

    api.py _calibrate_all_params only handles QuantMixin._weight_quantizer/_bias_quantizer;
    MoE uses _w13/_w2_weight_quantizer and returns None for _weight_quantizer, so MoE weights are never calibrated.
    This class calls calibrate_moe_weight_params after standard calibration, so MoE calibration is under _do_calibration.
    """

    def _calibrate_all_params(self, model: torch.nn.Module) -> None:
        super()._calibrate_all_params(model)
        calibrate_moe_weight_params(model)


class _VllmCalibrationProxy(torch.nn.Module):
    def __init__(self, worker: "QuarkFakeQuantWorker", model: torch.nn.Module) -> None:
        super().__init__()
        self._worker = worker
        self._model = model

    def forward(self, input_ids: torch.Tensor) -> Any:
        if torch.is_tensor(input_ids):
            if input_ids.dim() > 1:
                input_ids_list = input_ids[0].cpu().tolist()
            else:
                input_ids_list = input_ids.cpu().tolist()
        else:
            input_ids_list = list(input_ids)
        return self._worker._execute_calibration_step(input_ids_list)

    def modules(self) -> Iterator[torch.nn.Module]:  # type: ignore[override]
        return self._model.modules()

    def named_modules(self, *args: Any, **kwargs: Any) -> Iterator[tuple[str, torch.nn.Module]]:  # type: ignore[override]
        return self._model.named_modules(*args, **kwargs)


class QuarkFakeQuantWorker(BaseWorker):
    def _log_quantized_modules(self, model: torch.nn.Module) -> None:
        quant_mixin_count = 0
        fake_quant_count = 0
        for module in model.modules():
            if isinstance(module, QuantMixin):
                quant_mixin_count += 1
            if isinstance(module, FakeQuantizeBase):
                fake_quant_count += 1
        logger.info("[QUARK] QuantMixin module count: %s", quant_mixin_count)
        logger.info("[QUARK] FakeQuantize module count: %s", fake_quant_count)
        if quant_mixin_count > 0 or fake_quant_count > 0:
            model.quark_quantized = True

    def _execute_calibration_step(self, input_ids_list: list[int]) -> Any:
        num_groups = len(self.model_runner.kv_cache_config.kv_cache_groups)
        empty_block_ids: tuple[list[Any], ...] = tuple([] for _ in range(num_groups))

        req_id = f"calib-{self._calib_step_idx}"
        self._calib_step_idx += 1

        new_req = _create_new_data_cls(
            NewRequestData,
            req_id=req_id,
            prompt_token_ids=input_ids_list,
            mm_kwargs=[],  # TODO: remove this when vllm <= 0.11 is outdated
            mm_hashes=[],  # TODO: remove this when vllm <= 0.11 is outdated
            mm_positions=[],  # TODO: remove this when vllm <= 0.11 is outdated
            mm_features=[],
            # NOTE:
            # vLLM SamplingParams requires max_tokens >= 1. We still keep max_tokens=1,
            # and mark this request finished in SchedulerOutput.
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
            block_ids=empty_block_ids,
            num_computed_tokens=0,
            lora_request=None,
        )

        scheduler_output = _create_new_data_cls(
            SchedulerOutput,
            scheduled_new_reqs=[new_req],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens={req_id: len(input_ids_list)},
            total_num_scheduled_tokens=len(input_ids_list),
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            num_common_prefix_blocks=[0] * num_groups,
            finished_req_ids=set(),
            free_encoder_mm_hashes=[],
            kv_connector_metadata=None,
            structured_output_request_ids={},  # TODO: remove this when vllm <= 0.11 is outdated
            grammar_bitmask=None,  # TODO: remove this when vllm <= 0.11 is outdated
        )
        output = self.execute_model(scheduler_output)
        if hasattr(self, "sample_tokens"):
            if output is None:  # TODO: make this default when vllm <= 0.11 is outdated
                self.sample_tokens(None)
        return output

    def _calibrate_with_quark(self, model: torch.nn.Module) -> torch.nn.Module:
        quark_config = _load_quark_config(self.model_runner)
        if quark_config is None:
            return model

        # Single-line to avoid interleaving with multi-TP worker logs
        logger.info("[QUARK] Quantization configuration: %s", str(quark_config).replace("\n", " "))
        _adapt_config_for_vllm(model, quark_config)
        tokenizer = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
            self.model_runner.model_config.tokenizer,
            trust_remote_code=True,
        )
        if tokenizer.pad_token != "<unk>" or tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        calib_dataloader = get_calib_dataloader(
            dataset_name=quant_config["dataset"],
            tokenizer=tokenizer,
            batch_size=1,
            num_calib_data=quant_config["calib_size"],
            device=self.device,
        )

        quantizer = VLLMModelQuantizer(quark_config)
        model = quantizer._prepare_model(model)

        proxy = _VllmCalibrationProxy(self, model)
        self._calib_step_idx = 0
        logger.info("[QUARK] Calibration start.")
        quantizer._do_calibration(proxy, calib_dataloader)
        logger.info("[QUARK] Calibration end.")

        model = quantizer._do_post_calib_optimization(model)

        # api.py freeze does not call module.freeze(), only weight/get_quant_weight. MoE overrides weight/get_quant_weight, handled by api.py.
        model = ModelQuantizer.freeze(model)
        self._log_quantized_modules(model)
        return model

    @torch.inference_mode()
    def determine_available_memory(self) -> int:
        model = self.model_runner.model
        if hasattr(model, "unwrap"):
            model = model.unwrap()
        with disable_compilation(model):
            return super().determine_available_memory()

    def compile_or_warm_up_model(self) -> None:
        register_vllm_quantization_plugins()

        # Load config to show kv_cache_quant_config in log (env-only quant_config has no kv_cache)
        _quark_cfg = _load_quark_config(self.model_runner)
        logger.info(
            "[QUARK] Worker env: QUANT_CFG=%s, QUANT_DATASET=%s, QUANT_CALIB_SIZE=%s, kv_cache_quant_config=%s",
            quant_config["quant_cfg"],
            quant_config["dataset"],
            quant_config["calib_size"],
            list(_quark_cfg.kv_cache_quant_config.keys()) if _quark_cfg and _quark_cfg.kv_cache_quant_config else None,
        )
        if quant_config["quant_cfg"]:
            model = self.model_runner.model
            if hasattr(model, "unwrap"):
                model = model.unwrap()
            # Set vLLM config context so that CustomOp initialization can access it
            with set_current_vllm_config(self.vllm_config), disable_compilation(model):
                self._calibrate_with_quark(model)
        else:
            logger.info("[QUARK] Quantization skipped because QUANT_CFG is empty.")
        super().compile_or_warm_up_model()
