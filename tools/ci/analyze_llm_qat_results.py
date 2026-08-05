#!/usr/bin/env python3
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

import argparse
import csv
import glob
import json
import os
import re
from dataclasses import dataclass
from typing import Any

import pandas as pd
import yaml

PPL_RE = re.compile(r"\[(?:[A-Z]+-)?INFO\]:?\s*Perplexity:\s*([0-9.]+)")
TIME_RE = re.compile(r"Time elapsed:\s*([\d:]+)")
ERROR_STATUSES = {"MISSING_RESULT", "MISSING_GOLDEN", "INVALID_GOLDEN"}
DIFF_STATUSES = {"REGRESSION", "IMPROVED"}
FAILURE_STATUSES = ERROR_STATUSES | DIFF_STATUSES


@dataclass
class GoldenEntry:
    eval_task: str
    metric_name: str | None
    baseline_golden_value: float | None
    quantized_golden_value: float | None
    baseline_threshold_abs: float
    quantized_threshold_abs: float


def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def format_float(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.4f}"


def format_diff_abs(value: float | None) -> str:
    return "N/A" if value is None else f"{value:+.4f}"


def load_matrix(matrix_yaml_path: str) -> list[dict[str, Any]]:
    with open(matrix_yaml_path, encoding="utf-8") as f:
        payload = yaml.safe_load(f) or {}
    include = payload.get("include", [])
    if not isinstance(include, list):
        raise ValueError(f"Unexpected matrix format in {matrix_yaml_path}")
    return include


def _parse_float(value: Any) -> float | None:
    if value in [None, "", "N/A"]:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _default_metric_candidates(task_name: str) -> list[str]:
    task = task_name.lower()
    if "wiki" in task or "ptb" in task or "pile" in task:
        return ["word_perplexity", "perplexity", "byte_perplexity", "bits_per_byte"]
    return ["acc", "acc_norm", "exact_match", "f1", "word_perplexity", "perplexity", "byte_perplexity", "bits_per_byte"]


def _metric_candidate_keys(metric_name: str | None, task_name: str) -> list[str]:
    metric_names = [metric_name] if metric_name else _default_metric_candidates(task_name)
    candidates = []
    for item in metric_names:
        if not item:
            continue
        candidates.append(item)
        base = item.split(",", 1)[0]
        candidates.append(base)
        candidates.append(f"{base},none")

    deduped = []
    for item in candidates:
        if item not in deduped:
            deduped.append(item)
    return deduped


def _infer_higher_is_better(metric_name: str | None) -> bool:
    metric_name = (metric_name or "").lower()
    lower_is_better_tokens = ["perplexity", "bits_per_byte", "loss", "error", "wer", "cer", "ter"]
    return not any(token in metric_name for token in lower_is_better_tokens)


def _supports_perplexity_log_fallback(metric_name: str | None) -> bool:
    return "perplexity" in (metric_name or "").lower()


def load_golden(golden_csv_path: str, default_threshold_abs: float) -> dict[tuple[str, str], GoldenEntry]:
    golden = {}
    with open(golden_csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            model_name = (row.get("model_name") or "").strip()
            if not model_name:
                continue
            eval_task = (row.get("eval_task") or "").strip()
            metric_name = (row.get("metric_name") or "").strip() or None

            # Keep backward-compatible fallbacks so existing CSVs do not break.
            threshold_abs = _parse_float(row.get("threshold_abs"))
            baseline_threshold_abs = _parse_float(row.get("baseline_threshold_abs"))
            quantized_threshold_abs = _parse_float(row.get("quantized_threshold_abs"))

            if threshold_abs is None:
                threshold_abs = _parse_float(row.get("threshold_pct"))
            if baseline_threshold_abs is None:
                baseline_threshold_abs = _parse_float(row.get("baseline_threshold_pct"))
            if quantized_threshold_abs is None:
                quantized_threshold_abs = _parse_float(row.get("quantized_threshold_pct"))

            shared_threshold = threshold_abs if threshold_abs is not None else default_threshold_abs
            golden[(model_name, eval_task)] = GoldenEntry(
                eval_task=eval_task,
                metric_name=metric_name,
                baseline_golden_value=_parse_float(row.get("baseline_golden_value"))
                if row.get("baseline_golden_value") not in [None, ""]
                else _parse_float(row.get("baseline_golden_ppl")),
                quantized_golden_value=_parse_float(row.get("quantized_golden_value"))
                if row.get("quantized_golden_value") not in [None, ""]
                else _parse_float(row.get("quantized_golden_ppl")),
                baseline_threshold_abs=baseline_threshold_abs
                if baseline_threshold_abs is not None
                else shared_threshold,
                quantized_threshold_abs=quantized_threshold_abs
                if quantized_threshold_abs is not None
                else shared_threshold,
            )
    return golden


def extract_last_ppl_from_log(log_path: str) -> float | None:
    if not log_path or not os.path.exists(log_path):
        return None
    ppl = None
    with open(log_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            match = PPL_RE.search(line)
            if match:
                ppl = float(match.group(1))
    return ppl


def extract_last_time_from_log(log_path: str) -> str:
    if not log_path or not os.path.exists(log_path):
        return "N/A"
    last_time = "N/A"
    with open(log_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            match = TIME_RE.search(line)
            if match:
                last_time = match.group(1)
    return last_time


def find_latest_file(log_dir: str, pattern: str) -> str | None:
    matches = glob.glob(os.path.join(log_dir, pattern))
    if not matches:
        return None
    return max(matches, key=os.path.getmtime)


def _extract_task_results(payload: dict[str, Any], task_name: str) -> dict[str, Any] | None:
    results = payload.get("results")
    if isinstance(results, dict):
        if task_name in results and isinstance(results[task_name], dict):
            return results[task_name]
        for key, value in results.items():
            if task_name in str(key) and isinstance(value, dict):
                return value
    return None


def _extract_higher_is_better(payload: dict[str, Any], task_name: str, metric_key: str | None) -> bool:
    if not metric_key:
        return _infer_higher_is_better(metric_key)

    task_flags = payload.get("higher_is_better", {}).get(task_name, {})
    if isinstance(task_flags, dict):
        for candidate in [metric_key, metric_key.split(",", 1)[0]]:
            if candidate in task_flags:
                return bool(task_flags[candidate])
    return _infer_higher_is_better(metric_key)


def extract_metric_from_result_json(
    result_json_path: str | None,
    task_name: str,
    metric_name: str | None = None,
) -> tuple[float | None, str | None, bool]:
    if not result_json_path or not os.path.exists(result_json_path):
        return None, metric_name, _infer_higher_is_better(metric_name)
    try:
        with open(result_json_path, encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None, metric_name, _infer_higher_is_better(metric_name)

    task_results = _extract_task_results(payload, task_name)
    if not isinstance(task_results, dict):
        return None, metric_name, _infer_higher_is_better(metric_name)

    for key in _metric_candidate_keys(metric_name, task_name):
        if key in task_results:
            parsed = _parse_float(task_results[key])
            if parsed is not None:
                return parsed, key.split(",", 1)[0], _extract_higher_is_better(payload, task_name, key)

    for key, value in task_results.items():
        if key == "alias" or "stderr" in str(key).lower():
            continue
        parsed = _parse_float(value)
        if parsed is not None:
            return parsed, key.split(",", 1)[0], _extract_higher_is_better(payload, task_name, key)
    return None, metric_name, _infer_higher_is_better(metric_name)


def compare_metric(
    actual: float | None,
    golden: float | None,
    threshold_abs: float,
    higher_is_better: bool,
) -> tuple[str, float | None]:
    if actual is None:
        return "MISSING_RESULT", None
    if golden is None:
        return "MISSING_GOLDEN", None

    delta_abs = actual - golden
    if abs(delta_abs) <= threshold_abs:
        return "PASS", delta_abs
    if higher_is_better:
        if delta_abs > 0:
            return "IMPROVED", delta_abs
        return "REGRESSION", delta_abs
    if delta_abs > 0:
        return "REGRESSION", delta_abs
    return "IMPROVED", delta_abs


def _lookup_golden_entry(
    golden: dict[tuple[str, str], GoldenEntry],
    model_name: str,
    eval_task: str,
    default_threshold_abs: float,
) -> GoldenEntry:
    return golden.get(
        (model_name, eval_task),
        golden.get(
            (model_name, ""),
            GoldenEntry(
                eval_task=eval_task,
                metric_name=None,
                baseline_golden_value=None,
                quantized_golden_value=None,
                baseline_threshold_abs=default_threshold_abs,
                quantized_threshold_abs=default_threshold_abs,
            ),
        ),
    )


def build_rows(
    matrix_entries: list[dict[str, Any]],
    golden: dict[tuple[str, str], GoldenEntry],
    log_dir: str,
    default_threshold_abs: float,
) -> list[dict[str, Any]]:
    rows = []
    for entry in matrix_entries:
        model_name = str(entry.get("model_name", "")).strip()
        eval_task = str(entry.get("eval_task", "wikitext")).strip()
        if not model_name:
            continue

        baseline_json = find_latest_file(log_dir, f"llm_qat_{model_name}_{eval_task}_non_quantized_eval_results*.json")
        quantized_json = find_latest_file(log_dir, f"llm_qat_{model_name}_{eval_task}_quantized_eval_results*.json")
        baseline_log = os.path.join(log_dir, f"llm_qat_{model_name}_test_bf16.log")
        quantized_log = os.path.join(log_dir, f"llm_qat_{model_name}_test_finetuned.log")
        finetune_log = os.path.join(log_dir, f"llm_qat_{model_name}_finetune.log")
        total_time_log = os.path.join(log_dir, f"llm_qat_{model_name}_total_time.log")

        golden_entry = _lookup_golden_entry(golden, model_name, eval_task, default_threshold_abs)
        requested_metric_name = golden_entry.metric_name
        expected_metric_name = requested_metric_name or _default_metric_candidates(eval_task)[0]

        baseline_actual, baseline_metric_name, baseline_higher_is_better = extract_metric_from_result_json(
            baseline_json, eval_task, requested_metric_name
        )
        if baseline_actual is None and _supports_perplexity_log_fallback(expected_metric_name or baseline_metric_name):
            baseline_actual = extract_last_ppl_from_log(baseline_log)
            baseline_metric_name = baseline_metric_name or expected_metric_name

        quantized_actual, quantized_metric_name, quantized_higher_is_better = extract_metric_from_result_json(
            quantized_json, eval_task, requested_metric_name
        )
        if quantized_actual is None and _supports_perplexity_log_fallback(
            expected_metric_name or quantized_metric_name
        ):
            quantized_actual = extract_last_ppl_from_log(quantized_log)
            quantized_metric_name = quantized_metric_name or expected_metric_name

        resolved_metric_name = (
            requested_metric_name or baseline_metric_name or quantized_metric_name or expected_metric_name
        )
        higher_is_better = baseline_higher_is_better
        if quantized_actual is not None:
            higher_is_better = quantized_higher_is_better

        baseline_status, baseline_diff_abs = compare_metric(
            baseline_actual,
            golden_entry.baseline_golden_value,
            golden_entry.baseline_threshold_abs,
            higher_is_better,
        )
        quantized_status, quantized_diff_abs = compare_metric(
            quantized_actual,
            golden_entry.quantized_golden_value,
            golden_entry.quantized_threshold_abs,
            higher_is_better,
        )

        rows.append(
            {
                "model_name": model_name,
                "eval_task": eval_task,
                "metric_name": resolved_metric_name,
                "higher_is_better": str(higher_is_better).lower(),
                "baseline_actual_value": format_float(baseline_actual),
                "baseline_golden_value": format_float(golden_entry.baseline_golden_value),
                "baseline_diff_abs": format_diff_abs(baseline_diff_abs),
                "baseline_threshold_abs": format_float(golden_entry.baseline_threshold_abs),
                "baseline_status": baseline_status,
                "quantized_actual_value": format_float(quantized_actual),
                "quantized_golden_value": format_float(golden_entry.quantized_golden_value),
                "quantized_diff_abs": format_diff_abs(quantized_diff_abs),
                "quantized_threshold_abs": format_float(golden_entry.quantized_threshold_abs),
                "quantized_status": quantized_status,
                "baseline_json": baseline_json or "",
                "quantized_json": quantized_json or "",
                "baseline_log": baseline_log,
                "quantized_log": quantized_log,
                "finetune_log": finetune_log,
                "baseline_time": extract_last_time_from_log(baseline_log),
                "quantized_time": extract_last_time_from_log(quantized_log),
                "finetune_time": extract_last_time_from_log(finetune_log),
                "total_time": extract_last_time_from_log(total_time_log),
            }
        )
    return rows


def build_phase_rows(rows: list[dict[str, Any]], statuses: set[str]) -> list[dict[str, Any]]:
    flattened = []
    for row in rows:
        for phase in ["baseline", "quantized"]:
            status = row[f"{phase}_status"]
            if status not in statuses:
                continue
            flattened.append(
                {
                    "model_name": row["model_name"],
                    "eval_task": row["eval_task"],
                    "metric_name": row["metric_name"],
                    "higher_is_better": row["higher_is_better"],
                    "phase": phase,
                    "actual_value": row[f"{phase}_actual_value"],
                    "golden_value": row[f"{phase}_golden_value"],
                    "diff_abs": row[f"{phase}_diff_abs"],
                    "threshold_abs": row[f"{phase}_threshold_abs"],
                    "status": status,
                    "result_json": row.get(f"{phase}_json", ""),
                    "log_path": row.get(f"{phase}_log", ""),
                }
            )
    return flattened


def write_results_csv(rows: list[dict[str, Any]], output_path: str) -> None:
    ensure_parent_dir(output_path)
    fieldnames = [
        "model_name",
        "eval_task",
        "metric_name",
        "higher_is_better",
        "baseline_actual_value",
        "baseline_golden_value",
        "baseline_diff_abs",
        "baseline_threshold_abs",
        "baseline_status",
        "quantized_actual_value",
        "quantized_golden_value",
        "quantized_diff_abs",
        "quantized_threshold_abs",
        "quantized_status",
        "baseline_time",
        "quantized_time",
        "finetune_time",
        "total_time",
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def render_overview_markdown(
    rows: list[dict[str, Any]],
    error_rows: list[dict[str, Any]],
    run_url: str | None = None,
) -> str:
    baseline_failed = sum(1 for row in rows if row["baseline_status"] in FAILURE_STATUSES)
    quantized_failed = sum(1 for row in rows if row["quantized_status"] in FAILURE_STATUSES)

    summary_table = pd.DataFrame(
        [
            {
                "Example Path": "torch/language_modeling/llm_qat",
                "Case Type": "Baseline Evaluation",
                "Total Case": len(rows),
                "Passed Case": len(rows) - baseline_failed,
                "Failed Case": baseline_failed,
            },
            {
                "Example Path": "torch/language_modeling/llm_qat",
                "Case Type": "Quantized Evaluation",
                "Total Case": len(rows),
                "Passed Case": len(rows) - quantized_failed,
                "Failed Case": quantized_failed,
            },
        ]
    )

    total_tests = len(rows) * 2
    total_failed = len(error_rows)
    total_passed = max(0, total_tests - total_failed)

    lines = [
        "## Test Results Overview",
        "",
    ]
    if run_url:
        lines.extend(
            [
                f"Run URL: {run_url}",
                "",
            ]
        )
    lines.extend(
        [
            summary_table.to_markdown(index=False),
            "",
            "## Failed Cases",
            "",
        ]
    )

    if error_rows:
        lines.append(pd.DataFrame(error_rows).to_markdown(index=False))
    else:
        lines.append("No failed cases.")

    lines.extend(
        [
            "",
            "## Summary",
            "",
            f"- **Total Tests**: {total_tests}",
            f"- **Failed Tests**: {total_failed}",
            f"- **Passed Tests**: {total_passed}",
            "",
        ]
    )

    if total_failed == 0:
        lines.append("All tests passed.")
    else:
        lines.append("Some tests failed. Threshold breaches are counted as failures.")

    return "\n".join(lines) + "\n"


def write_overview_markdown(
    rows: list[dict[str, Any]],
    error_rows: list[dict[str, Any]],
    output_path: str,
    run_url: str | None = None,
) -> None:
    ensure_parent_dir(output_path)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(render_overview_markdown(rows, error_rows, run_url))


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze weekly LLM QAT regression results.")
    parser.add_argument("--matrix_yaml", required=True, help="Path to matrix YAML used by weekly_llm_qat.")
    parser.add_argument("--golden_csv", required=True, help="Path to QAT golden CSV.")
    parser.add_argument("--log_dir", required=True, help="Directory containing QAT logs and eval result JSONs.")
    parser.add_argument("--results_csv", required=True, help="Path to output detailed results CSV.")
    parser.add_argument("--overview_md", required=True, help="Path to output overview Markdown.")
    parser.add_argument("--default_threshold_abs", type=float, default=0.15, help="Default allowed absolute delta.")
    parser.add_argument("--run_url", default=None, help="Workflow run URL for the report.")
    args = parser.parse_args()

    matrix_entries = load_matrix(args.matrix_yaml)
    golden = load_golden(args.golden_csv, args.default_threshold_abs)
    rows = build_rows(matrix_entries, golden, args.log_dir, args.default_threshold_abs)
    error_rows = build_phase_rows(rows, FAILURE_STATUSES)

    write_results_csv(rows, args.results_csv)
    write_overview_markdown(rows, error_rows, args.overview_md, args.run_url)

    print(f"QAT results CSV written to: {args.results_csv}")
    print(f"QAT overview Markdown written to: {args.overview_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
