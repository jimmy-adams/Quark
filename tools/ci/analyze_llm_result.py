#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import argparse
import csv
import decimal
import json
import os
import re
from datetime import UTC, datetime

import pandas as pd


# -----------------------------
# Format number to 4 decimal places
def format_ppl(val):
    try:
        return f"{float(val):.4f}"
    except Exception:
        return val  # keep "N/A" or invalid string


# -----------------------------
# Extract ppl and time from a log file
def extract_ppl_and_time(log_path):
    if not os.path.exists(log_path):
        return "N/A", "N/A"

    ppl_re = re.compile(r"\[(?:[A-Z]+-)?INFO\]:?\s*Perplexity:\s*([0-9.]+)")
    time_re = re.compile(r"Time elapsed:\s*([\d:]+)")

    ppl_list = []
    time_list = []
    try:
        with open(log_path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                m = ppl_re.search(line)
                if m:
                    ppl_list.append(format_ppl(m.group(1)))
                t = time_re.search(line)
                if t:
                    time_list.append(t.group(1))
    except Exception:
        return "N/A", "N/A"

    ppl_str = ";".join(ppl_list) if ppl_list else "N/A"
    time_str = ";".join(time_list) if time_list else "N/A"
    return ppl_str, time_str


# -----------------------------
# Split a CSV cell that may contain multiple models
def split_models_field(cell):
    if cell is None:
        return []
    cell = str(cell).strip()
    if cell == "":
        return []
    parts = re.split(r"[;,]\s*", cell)
    return [p.strip() for p in parts if p.strip()]


# -----------------------------
# Load golden PPL from CSV
def load_golden_ppl(golden_csv_path):
    golden_data = {}
    with open(golden_csv_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        headers = next(reader)
        model_names = headers[1:]
        for row in reader:
            config_name = row[0]
            golden_data[config_name] = {}
            for i, val in enumerate(row[1:]):
                model = model_names[i]
                golden_data[config_name][model] = format_ppl(val) if val else "N/A"
    return golden_data


# -----------------------------
# Compare single PPL vs golden
def compare_single_acc(num_a, num_b):
    th_inc = decimal.Decimal("0.001")
    th_dec = decimal.Decimal("-0.001")
    if num_b in ["N/A", ""] or num_a in ["N/A", ""]:
        return "ERROR"
    num_a = decimal.Decimal(str(num_a))
    num_b = decimal.Decimal(str(num_b))
    result = (num_b - num_a) / num_a
    if result >= th_inc:
        return f"{result:.4f} > {th_inc}"
    elif result <= th_dec:
        return f"{result:.4f} < {th_dec}"
    elif result == 0:
        return "="
    else:
        return "~"


# -----------------------------
# Generate results CSV and analyze errors/diffs
def generate_results_csv(config_csv_path, results_csv_path, golden_csv_path, overview_md, log_dir=".", cli=False):
    golden_data = load_golden_ppl(golden_csv_path)
    rows_out = []

    err_rows = []
    diff_rows = []

    with open(config_csv_path, newline="", encoding="utf-8") as inf:
        reader = csv.DictReader(inf)
        for row in reader:
            config_name = row.get("config_name", "").strip()
            if not config_name:
                continue

            hf_models = split_models_field(row.get("hf_models", ""))
            quant_models = split_models_field(row.get("quant_models", ""))
            onnx_models = split_models_field(row.get("onnx_models", ""))
            gguf_models = split_models_field(row.get("gguf_models", ""))

            if not cli:
                # -----------------------------
                # Quant models
                for model in quant_models:
                    log_path = os.path.join(log_dir, f"{model}_{config_name}.log")
                    ppl, time_str = extract_ppl_and_time(log_path)
                    golden_ppl = golden_data.get(config_name, {}).get(model, "N/A")
                    rows_out.append(
                        {
                            "config_name": config_name,
                            "model_name": model,
                            "export": "false",
                            "ppl": ppl,
                            "golden_ppl": golden_ppl,
                            "time": time_str,
                        }
                    )
                    comp_res = compare_single_acc(golden_ppl, ppl.split(";")[0] if ";" in str(ppl) else ppl)
                    if comp_res == "ERROR":
                        err_rows.append(
                            {
                                "config_name": config_name,
                                "model_name": model,
                                "ppl": ppl,
                                "golden_ppl": golden_ppl,
                                "time": time_str,
                                "diff": comp_res,
                            }
                        )
                    elif comp_res not in ["=", "~"]:
                        diff_rows.append(
                            {
                                "config_name": config_name,
                                "model_name": model,
                                "ppl": ppl,
                                "golden_ppl": golden_ppl,
                                "time": time_str,
                                "diff": comp_res,
                            }
                        )

                # -----------------------------
                # HF models
                for model in hf_models:
                    export_log = os.path.join(log_dir, f"{model}_{config_name}_export_hf_format.log")
                    import_log = os.path.join(log_dir, f"{model}_{config_name}_import_hf_format.log")
                    export_ppl, export_time = extract_ppl_and_time(export_log)
                    import_ppl, import_time = extract_ppl_and_time(import_log)
                    ppl_cell = f"{export_ppl};{import_ppl}"
                    time_cell = f"{export_time};{import_time}"
                    golden_ppl = golden_data.get(config_name, {}).get(model, "N/A")
                    rows_out.append(
                        {
                            "config_name": config_name,
                            "model_name": model,
                            "export": "hf",
                            "ppl": ppl_cell,
                            "golden_ppl": golden_ppl,
                            "time": time_cell,
                        }
                    )

                    export_comp = compare_single_acc(golden_ppl, export_ppl)
                    import_comp = compare_single_acc(golden_ppl, import_ppl)

                    if export_comp == "ERROR" or import_comp == "ERROR":
                        err_rows.append(
                            {
                                "config_name": config_name,
                                "model_name": model,
                                "ppl": ppl_cell,
                                "golden_ppl": golden_ppl,
                                "time": time_cell,
                                "diff": f"export:{export_comp};import:{import_comp}",
                            }
                        )
                    elif export_comp not in ["=", "~"] or import_comp not in ["=", "~"]:
                        diff_rows.append(
                            {
                                "config_name": config_name,
                                "model_name": model,
                                "ppl": ppl_cell,
                                "golden_ppl": golden_ppl,
                                "time": time_cell,
                                "diff": f"export:{export_comp};import:{import_comp}",
                            }
                        )

                # -----------------------------
                # ONNX models
                for model in onnx_models:
                    log_path = os.path.join(log_dir, f"{model}_{config_name}_export_onnx.log")
                    ppl, time_str = extract_ppl_and_time(log_path)
                    golden_ppl = golden_data.get(config_name, {}).get(model, "N/A")
                    rows_out.append(
                        {
                            "config_name": config_name,
                            "model_name": model,
                            "export": "onnx",
                            "ppl": ppl,
                            "golden_ppl": golden_ppl,
                            "time": time_str,
                        }
                    )
                    comp_res = compare_single_acc(golden_ppl, ppl.split(";")[0] if ";" in str(ppl) else ppl)
                    if comp_res == "ERROR":
                        err_rows.append(
                            {
                                "config_name": config_name,
                                "model_name": model,
                                "ppl": ppl,
                                "golden_ppl": golden_ppl,
                                "time": time_str,
                                "diff": comp_res,
                            }
                        )
                    elif comp_res not in ["=", "~"]:
                        diff_rows.append(
                            {
                                "config_name": config_name,
                                "model_name": model,
                                "ppl": ppl,
                                "golden_ppl": golden_ppl,
                                "time": time_str,
                                "diff": comp_res,
                            }
                        )

                # -----------------------------
                # GGUF models
                for model in gguf_models:
                    log_path = os.path.join(log_dir, f"{model}_{config_name}_export_gguf.log")
                    ppl, time_str = extract_ppl_and_time(log_path)
                    golden_ppl = golden_data.get(config_name, {}).get(model, "N/A")
                    rows_out.append(
                        {
                            "config_name": config_name,
                            "model_name": model,
                            "export": "gguf",
                            "ppl": ppl,
                            "golden_ppl": golden_ppl,
                            "time": time_str,
                        }
                    )
                    comp_res = compare_single_acc(golden_ppl, ppl.split(";")[0] if ";" in str(ppl) else ppl)
                    if comp_res == "ERROR":
                        err_rows.append(
                            {
                                "config_name": config_name,
                                "model_name": model,
                                "ppl": ppl,
                                "golden_ppl": golden_ppl,
                                "time": time_str,
                                "diff": comp_res,
                            }
                        )
                    elif comp_res not in ["=", "~"]:
                        diff_rows.append(
                            {
                                "config_name": config_name,
                                "model_name": model,
                                "ppl": ppl,
                                "golden_ppl": golden_ppl,
                                "time": time_str,
                                "diff": comp_res,
                            }
                        )
            else:
                for model in hf_models:
                    export_log = os.path.join(log_dir, f"{model}_{config_name}_cli.log")
                    export_ppl, export_time = extract_ppl_and_time(export_log)
                    ppl_cell = f"{export_ppl}"
                    time_cell = f"{export_time}"
                    golden_ppl = golden_data.get(config_name, {}).get(model, "N/A")
                    rows_out.append(
                        {
                            "config_name": config_name,
                            "model_name": model,
                            "export": "hf",
                            "ppl": ppl_cell,
                            "golden_ppl": golden_ppl,
                            "time": time_cell,
                        }
                    )

                    export_comp = compare_single_acc(golden_ppl, export_ppl)

                    if export_comp == "ERROR":
                        err_rows.append(
                            {
                                "config_name": config_name,
                                "model_name": model,
                                "ppl": ppl_cell,
                                "golden_ppl": golden_ppl,
                                "time": time_cell,
                                "diff": f"export:{export_comp}",
                            }
                        )
                    elif export_comp not in ["=", "~"]:
                        diff_rows.append(
                            {
                                "config_name": config_name,
                                "model_name": model,
                                "ppl": ppl_cell,
                                "golden_ppl": golden_ppl,
                                "time": time_cell,
                                "diff": f"export:{export_comp}",
                            }
                        )

    # -----------------------------
    # Write results CSV
    fieldnames = ["config_name", "model_name", "export", "ppl", "golden_ppl", "time"]
    with open(results_csv_path, "w", newline="", encoding="utf-8") as outf:
        writer = csv.DictWriter(outf, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows_out:
            writer.writerow(r)

    with open(overview_md, "w", encoding="utf-8") as f:
        f.write("## Failed Cases\n\n")
        if err_rows:
            df_err = pd.DataFrame(err_rows)
            f.write(df_err.to_markdown(index=False))
        f.write("\n\n## PPL Differences\n\n")
        if diff_rows:
            df_diff = pd.DataFrame(diff_rows)
            f.write(df_diff.to_markdown(index=False))

    print(f"Results CSV: {results_csv_path}")
    print(f"Overview Markdown: {overview_md}")

    return {
        "results_df": pd.DataFrame(rows_out),
        "errors_df": pd.DataFrame(err_rows),
        "diffs_df": pd.DataFrame(diff_rows),
        "results_csv": results_csv_path,
        "overview_md": overview_md,
    }


def analyze_llm_results(
    config_csv, golden_csv, log_dir=".", output_prefix="llm", cli=False, merged_json=None, report_period="nightly"
):
    results_csv = f"{output_prefix}_results.csv"
    overview_md = f"{output_prefix}_overview.md"
    result = generate_results_csv(config_csv, results_csv, golden_csv, overview_md, log_dir, cli)
    if merged_json:
        merge_experiment_reports(
            config_csv,
            log_dir,
            merged_json,
            cli=cli,
            errors_df=result.get("errors_df"),
            diffs_df=result.get("diffs_df"),
            golden_csv_path=golden_csv,
            report_period=report_period,
        )
    return result


# -----------------------------
# Extract the value of --quant_algo from a base_params string, e.g.:
#   "--quant_scheme w_uint4_per_group_asym --quant_algo awq --calib_dataset pileval"
#   → "awq"
def _parse_quant_algo(base_params):
    if not base_params:
        return None
    m = re.search(r"--quant_algo\s+(\S+)", base_params)
    return m.group(1) if m else None


def _current_utc_timestamp():
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_report_period(report_period):
    period = (report_period or "nightly").strip().lower()
    return period or "nightly"


# -----------------------------
# Build a placeholder entry for a test case that produced no JSON report
def _make_stub_entry(model_name, quant_scheme=None, quant_algo=None):
    name = "/".join(filter(None, [model_name, quant_scheme, quant_algo]))
    return {
        "experiment": {
            "name": name,
            "model": model_name,
            "settings": {
                "quantization_scheme": quant_scheme or None,
                "quantization_algorithm": quant_algo or None,
                "calibration_dataset_name": None,
                "calibration_dataset_num_samples": None,
                "calibration_dataset_sequence_length": None,
                "calibration_dataset_batch_size": None,
                "model_export_format": None,
            },
            "timestamp": _current_utc_timestamp(),
        },
        "metrics": [
            {
                "name": "Perplexity",
                "value": None,
                "metadata": "FAILED - no report generated",
            }
        ],
        "metadata": {},
    }


# -----------------------------
# Enrich every metric entry with golden PPL and human-readable diff description.
def _enrich_metric_metadata(entry, config_name, model, golden_data):
    golden_ppl = golden_data.get(config_name, {}).get(model, "N/A")
    for metric in entry.get("metrics", []):
        value = metric.get("value")
        if value is None:
            diff_str = "N/A"
        else:
            try:
                actual = float(value)
                if golden_ppl == "N/A":
                    diff_str = "N/A"
                else:
                    golden = float(golden_ppl)
                    if golden == 0:
                        diff_str = "N/A"
                    else:
                        delta_pct = (actual - golden) / golden * 100
                        if abs(delta_pct) < 1e-6:
                            diff_str = "no change"
                        elif delta_pct > 0:
                            diff_str = f"rises by {delta_pct:.4f}%"
                        else:
                            diff_str = f"drops by {abs(delta_pct):.4f}%"
            except (ValueError, ZeroDivisionError):
                diff_str = "N/A"
        metric["metadata"] = json.dumps({"golden": golden_ppl, "diff": diff_str})


def _round_metric_values(entry, digits=4):
    for metric in entry.get("metrics", []):
        value = metric.get("value")
        if value is None or isinstance(value, bool):
            continue
        if isinstance(value, int | float):
            metric["value"] = round(float(value), digits)


# -----------------------------
# Merge all per-job experiment_report_llm_ptq JSON files into one consolidated file.
# For every (model, config_name) pair listed in config_csv that has no corresponding
# JSON file (i.e. the test job failed / never ran), a stub entry with PPL = null is
# added so that downstream tooling always has a complete picture.
# Works for both regular PTQ and CLI PTQ config CSVs (same JSON naming convention):
#   experiment_report_llm_ptq_{model_name}_{cfg_name}.json
def merge_experiment_reports(
    config_csv_path,
    log_dir,
    output_json_path,
    cli=False,
    errors_df=None,
    diffs_df=None,
    golden_csv_path=None,
    report_period="nightly",
):
    merged_data = []
    seen_keys = set()  # guard against duplicate (model, config) pairs in the CSV

    json_prefix = "experiment_report_cli" if cli else "experiment_report_llm_ptq"
    golden_data = load_golden_ppl(golden_csv_path) if golden_csv_path else {}

    with open(config_csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            config_name = row.get("config_name", "").strip()
            if not config_name:
                continue

            quant_scheme = row.get("quant_scheme", "").strip() or None
            # Prefer the first-class quant_algo column; fall back to parsing it out
            # of base_params for older matrices that still embed it inline.
            quant_algo = (row.get("quant_algo", "") or "").strip() or _parse_quant_algo(row.get("base_params", ""))
            if quant_algo and quant_algo.lower() == "none":
                quant_algo = None
            quant_algo = quant_algo or None

            # CLI CSV only has hf_models; regular CSV has all four columns.
            # split_models_field handles missing/empty columns gracefully.
            all_models = (
                split_models_field(row.get("hf_models", ""))
                + split_models_field(row.get("quant_models", ""))
                + split_models_field(row.get("onnx_models", ""))
                + split_models_field(row.get("gguf_models", ""))
            )

            for model in all_models:
                key = (model, config_name)
                if key in seen_keys:
                    continue
                seen_keys.add(key)

                json_filename = f"{json_prefix}_{model}_{config_name}.json"
                json_path = os.path.join(log_dir, json_filename)

                if os.path.exists(json_path):
                    try:
                        with open(json_path, encoding="utf-8") as jf:
                            report = json.load(jf)
                        for entry in report.get("data", []):
                            _round_metric_values(entry)
                            _enrich_metric_metadata(entry, config_name, model, golden_data)
                            merged_data.append(entry)
                    except Exception as exc:
                        print(f"Warning: failed to read {json_path}: {exc}")
                        stub = _make_stub_entry(model, quant_scheme=quant_scheme, quant_algo=quant_algo)
                        _enrich_metric_metadata(stub, config_name, model, golden_data)
                        merged_data.append(stub)
                else:
                    print(f"Missing JSON (test likely failed): {json_filename}")
                    stub = _make_stub_entry(model, quant_scheme=quant_scheme, quant_algo=quant_algo)
                    _enrich_metric_metadata(stub, config_name, model, golden_data)
                    merged_data.append(stub)

    # -----------------------------
    # Compute summary statistics and append a summary entry
    total = len(merged_data)
    # runtime_failed: test produced no valid PPL (log missing or test crashed)
    # → sourced from errors_df (compare result = "ERROR", i.e. ppl = "N/A")
    runtime_failed = len(errors_df) if (errors_df is not None and not errors_df.empty) else 0
    # accuracy_failed: test ran and produced a PPL, but the value exceeded the
    # allowed deviation from golden (|Δ| > 0.5%) → sourced from diffs_df
    accuracy_failed = len(diffs_df) if (diffs_df is not None and not diffs_df.empty) else 0
    total_failed = runtime_failed + accuracy_failed
    passed = max(0, total - total_failed)
    other_failed = max(0, total - passed - total_failed)

    report_period = _normalize_report_period(report_period)
    summary_key = f"quark-summary/{report_period}"
    timestamp = _current_utc_timestamp()
    summary_entry = {
        "experiment": {
            "name": summary_key,
            "model": summary_key,
            "settings": {
                "source": "summary",
                "period": report_period,
            },
            "timestamp": timestamp,
        },
        "metrics": [
            {
                "name": "Perplexity",
                "value": round(passed / total, 4) if total > 0 else 0.0,
                "metadata": "",
            }
        ],
        "metadata": {
            "total_test_cases": total,
            "passed": passed,
            "total failed": total_failed,
            "runtime_failed": runtime_failed,
            "accuracy_failed": accuracy_failed,
            "other_failed": other_failed,
        },
    }
    merged_data.append(summary_entry)

    result = {"version": 1, "data": merged_data}

    with open(output_json_path, "w", encoding="utf-8") as jf:
        json.dump(result, jf, indent=2)

    print(f"Merged experiment report written to: {output_json_path}  ({len(merged_data)} entries)")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_csv", type=str, required=True, help="Path to stage/config CSV file")
    parser.add_argument("--results_csv", type=str, required=True, help="Path to output results CSV file")
    parser.add_argument("--golden_csv", type=str, required=True, help="Path to golden PPL CSV file")
    parser.add_argument("--overview_md", type=str, required=True, help="Path to output overview markdown")
    parser.add_argument("--log_dir", type=str, default=".", help="Directory containing log files")
    parser.add_argument("--cli", action="store_true", default=False, help="Generated via CLI call")
    parser.add_argument(
        "--merged_json",
        type=str,
        default=None,
        help="(Optional) Path to write a single merged experiment report JSON. "
        "Entries for missing JSON files (failed tests) are included with metrics = null.",
    )
    parser.add_argument(
        "--report_period",
        type=str,
        default="nightly",
        help="Summary scope label for merged JSON entries, e.g. nightly or weekly.",
    )
    args = parser.parse_args()

    result = generate_results_csv(
        args.config_csv, args.results_csv, args.golden_csv, args.overview_md, args.log_dir, args.cli
    )
    if args.merged_json:
        merge_experiment_reports(
            args.config_csv,
            args.log_dir,
            args.merged_json,
            cli=args.cli,
            errors_df=result.get("errors_df"),
            diffs_df=result.get("diffs_df"),
            golden_csv_path=args.golden_csv,
            report_period=args.report_period,
        )
