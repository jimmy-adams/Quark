#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""High-level mixed-precision search orchestration."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from quark.torch import export_safetensors
from quark.torch.quantization.api import ModelQuantizer
from quark.torch.utils.llm import preprocess_for_quantization

from .config import ConfigEvalResult, MixPrecisionConfig, SearchResult
from .eval import evaluate_gsm8k_offline, evaluate_ppl_offline
from .run_helpers import (
    _find_roofline_start_config,
    _get_hardware_search_policy,
    _next_roofline_neighbor,
    _roofline_search_order,
    _should_stop_search_early,
    build_vllm_engine_kwargs,
    compute_and_display_roofline,
    display_results,
    extract_tp_from_vllm_args,
    load_transformers_model,
)
from .searcher import ConfigSearcher
from .switcher import apply_quant_config
from .utils import categorize_layers, create_qconfig_from_quant_config

logger = logging.getLogger(__name__)


def _require_successful_evaluation(
    results: list[ConfigEvalResult],
    errors: list[str],
    total_configs: int,
) -> None:
    """Raise a useful error when every candidate evaluation failed."""
    if results:
        return
    detail = errors[0] if errors else "unknown error"
    raise RuntimeError(f"All {total_configs} candidate evaluations failed; first error: {detail}")


class MixPrecisionQuantizer:
    """Run hardware-aware mixed-precision search with one reusable vLLM engine."""

    def __init__(self, config: MixPrecisionConfig) -> None:
        config.validate()
        self.config = config
        self.result: SearchResult | None = None
        self.model_path: str | None = None

    def _evaluate(self, llm: Any, metric_name: str) -> float:
        if metric_name == "ppl":
            result = evaluate_ppl_offline(
                llm,
                seq_len=self.config.ppl_seq_len,
                max_chunks=self.config.ppl_max_chunks or None,
            )
            return float(result["ppl"])

        result = evaluate_gsm8k_offline(
            llm,
            num_questions=min(self.config.eval_num_samples, 1319),
            max_tokens=self.config.eval_max_new_tokens,
        )
        return float(result["accuracy"])

    def _is_valid(self, value: float, baseline: float | None, metric_name: str) -> bool:
        if baseline is None:
            return True
        if metric_name == "ppl":
            return value <= baseline * self.config.eval_threshold
        return value >= baseline * (2.0 - self.config.eval_threshold)

    @staticmethod
    def _reset_runtime_caches(llm: Any) -> None:
        llm.reset_prefix_cache()
        if hasattr(llm, "reset_mm_cache"):
            llm.reset_mm_cache()

    def search(self, model_path: str, runtime_args: list[str] | None = None) -> SearchResult:
        """Search mixed-precision candidates for ``model_path``."""
        start_time = time.perf_counter()
        runtime_args = list(runtime_args or [])
        self.model_path = model_path.rstrip("/")

        logger.info("Loading meta model for QConfig generation: %s", self.model_path)
        model = load_transformers_model(self.model_path, torch_dtype="auto", device_map="meta")
        try:
            preprocess_for_quantization(model)
        except ValueError as exc:
            logger.warning("preprocess_for_quantization skipped: %s", exc)

        detected_partitions = set(categorize_layers(model, exclude_patterns=self.config.exclude_patterns).keys())
        logger.info("Detected model partitions: %s", sorted(detected_partitions))

        searcher = ConfigSearcher(
            search_config=self.config._build_search_config(),
            hardware=self.config.hardware_target,
            available_partitions=detected_partitions or None,
        )
        all_available_configs = searcher.generate_sorted_configs()
        total_configs_available = len(all_available_configs)
        all_configs = all_available_configs
        if self.config.max_configs is not None:
            all_configs = all_configs[: self.config.max_configs]
        if not all_configs:
            raise RuntimeError("Mixed-precision search generated no candidate configurations.")
        logger.info(
            "Generated %d candidate configs (%d available before max_configs)",
            len(all_configs),
            total_configs_available,
        )

        policy = _get_hardware_search_policy(self.config.hardware_target)
        num_gpus = extract_tp_from_vllm_args(runtime_args)
        roofline_scores = compute_and_display_roofline(
            all_configs,
            model=model,
            gpu_type=policy.gpu_type,
            num_gpus=num_gpus,
            exclude_patterns=self.config.exclude_patterns,
        )
        start_idx = _find_roofline_start_config(
            all_configs,
            roofline_scores,
            policy.anchor_mode,
        )
        fallback_order = _roofline_search_order(all_configs, roofline_scores, start_idx)

        from vllm import LLM

        metric_name = self.config.eval_metrics[0] if self.config.eval_metrics else "gsm8k"
        quant_dataset = os.environ.get("QUANT_DATASET", "pileval")
        saved_quant_cfg = os.environ.pop("QUANT_CFG", None)
        llm = None
        results: list[ConfigEvalResult] = []
        errors: list[str] = []
        best_result: ConfigEvalResult | None = None
        baseline_value: float | None = None
        baseline_metrics: dict[str, float | str]

        try:
            llm = LLM(
                model=self.model_path,
                worker_cls="quark.experimental.torch.plugin.fakequant_worker.QuarkFakeQuantWorker",
                **build_vllm_engine_kwargs(runtime_args, LLM),
            )

            if self.config.skip_baseline_eval:
                baseline_metrics = {metric_name: "SKIPPED"}
                logger.info("Skipping baseline eval")
            else:
                logger.info("Evaluating baseline (%s)...", metric_name)
                baseline_value = self._evaluate(llm, metric_name)
                baseline_metrics = {metric_name: baseline_value}
                logger.info("Baseline %s: %.4f", metric_name, baseline_value)

            visited: set[int] = set()
            current_idx: int | None = start_idx
            fallback_pos = 0

            while current_idx is not None:
                visited.add(current_idx)
                quant_config = all_configs[current_idx]
                display_rank = current_idx + 1
                roofline_score = roofline_scores[current_idx]
                logger.info(
                    "Config idx=%d (original rank %d/%d, roofline_score=%.4f): %s",
                    current_idx,
                    display_rank,
                    len(all_configs),
                    roofline_score,
                    quant_config,
                )

                requantized = False
                is_valid = False
                evaluated_ok = False
                try:
                    qconfig = create_qconfig_from_quant_config(
                        model=model,
                        config=quant_config,
                        exclude_patterns=self.config.exclude_patterns,
                        min_kv_scale=self.config.min_kv_scale,
                    )

                    self._reset_runtime_caches(llm)
                    requant_result = llm.collective_rpc(
                        "requantize_with_config",
                        args=(
                            qconfig.to_dict(),
                            quant_dataset,
                            int(self.config.num_calib_samples),
                            int(self.config.calib_seq_len),
                        ),
                    )
                    requantized = True
                    logger.info("  requantize result: %s", requant_result[0] if requant_result else None)

                    metric_value = self._evaluate(llm, metric_name)
                    is_valid = self._is_valid(metric_value, baseline_value, metric_name)
                    evaluated_ok = True
                    relative_change = {
                        metric_name: ((metric_value - baseline_value) / baseline_value if baseline_value else 0.0)
                    }
                    eval_result = ConfigEvalResult(
                        config=quant_config,
                        metrics={metric_name: metric_value},
                        relative_change=relative_change,
                        is_valid=is_valid,
                        rank=display_rank,
                    )
                    results.append(eval_result)
                    logger.info("  %s: %.4f, valid: %s", metric_name, metric_value, is_valid)

                    if is_valid:
                        best_idx = best_result.rank - 1 if best_result is not None else None
                        if best_result is None or (
                            (roofline_scores[current_idx], current_idx) > (roofline_scores[best_idx], best_idx)
                        ):
                            best_result = eval_result
                except Exception as exc:
                    error = f"config idx={current_idx}: {type(exc).__name__}: {exc}"
                    errors.append(error)
                    logger.exception("Error evaluating config %s", quant_config)
                finally:
                    if requantized:
                        reset_result = llm.collective_rpc("reset_to_original")
                        if not all(reset_result):
                            raise RuntimeError(f"reset_to_original failed: {reset_result}")
                    self._reset_runtime_caches(llm)

                # Only an actual accuracy result can close the frontier. A failed
                # evaluation (OOM, RPC, kernel error) leaves is_valid=False but must
                # not be mistaken for an invalid accuracy result that stops the search.
                if evaluated_ok and _should_stop_search_early(
                    early_stop=self.config.early_stop,
                    is_valid=is_valid,
                    current_idx=current_idx,
                    scores=roofline_scores,
                    visited=visited,
                    has_valid_config=best_result is not None,
                ):
                    logger.info("Early stop: adjacent roofline accuracy frontier reached.")
                    break

                next_idx = _next_roofline_neighbor(
                    scores=roofline_scores,
                    visited=visited,
                    current_idx=current_idx,
                    move_higher=is_valid,
                )
                if next_idx is None and not self.config.early_stop:
                    while fallback_pos < len(fallback_order):
                        candidate = fallback_order[fallback_pos]
                        fallback_pos += 1
                        if candidate not in visited:
                            next_idx = candidate
                            break
                current_idx = next_idx
        finally:
            if llm is not None:
                del llm
            if saved_quant_cfg is not None:
                os.environ["QUANT_CFG"] = saved_quant_cfg
            else:
                os.environ.pop("QUANT_CFG", None)

        _require_successful_evaluation(results, errors, len(all_configs))
        search_result = SearchResult(
            best_config=best_result.config if best_result else None,
            all_results=results,
            baseline_metrics=baseline_metrics,
            total_configs_evaluated=len(results),
            total_configs_available=total_configs_available,
            search_time_seconds=time.perf_counter() - start_time,
            granularity=self.config.search_granularity,
            hardware=self.config.hardware_target,
        )
        display_results(
            search_result,
            metric_name,
            model_path=self.model_path,
            gpu_type=policy.gpu_type,
            num_gpus=num_gpus,
            model=model,
            exclude_patterns=self.config.exclude_patterns,
        )
        self.result = search_result
        return search_result

    def export_best(self, output_dir: str | None = None) -> Path:
        """Export the best configuration found by :meth:`search`."""
        if self.result is None or self.result.best_config is None or self.model_path is None:
            raise RuntimeError("No successful best configuration is available. Run search() first.")

        destination = Path(output_dir or (Path(self.model_path).name + "-bestquantconfig"))
        model = load_transformers_model(self.model_path, torch_dtype="auto", device_map="auto")
        tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        quantized_model = apply_quant_config(
            model=model,
            config=self.result.best_config,
            tokenizer=tokenizer,
            num_calib_samples=self.config.num_calib_samples,
            calib_seq_len=self.config.calib_seq_len,
            hardware=self.config.hardware_target,
            exclude_patterns=self.config.exclude_patterns,
            min_kv_scale=self.config.min_kv_scale,
        )
        quantized_model = ModelQuantizer.freeze(quantized_model)
        destination.mkdir(parents=True, exist_ok=True)
        export_safetensors(quantized_model, str(destination))
        tokenizer.save_pretrained(str(destination))
        logger.info("Model saved to %s", destination)
        return destination


__all__ = ["MixPrecisionQuantizer"]
