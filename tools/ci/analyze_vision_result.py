#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import argparse  # Import argparse module
import contextlib
import decimal
import json
import os
import re

import pandas as pd

# Define list of vision models and quantization types
vision_model_list = ["resnet18", "mobilenetv2"]
vision_quant_type_list = ["ptq", "qat"]


def search_vision_top1(text):
    """
    Extract top-1 accuracy from a log line.
    """
    match = re.search(r"\bAcc@1 (\d+\.\d+)", text)
    if match:
        return f"{float(match.group(1)):.4f}"
    return "N/A"


def get_vision_result(model_list, quant_type_list, log_dir):
    """
    Get accuracy results for all vision models and quantization types from log files.
    """
    df = pd.DataFrame(index=model_list, columns=quant_type_list)
    for model_name in model_list:
        log_file = os.path.join(log_dir, f"{model_name}.log")
        ptq_result = qat_result = "N/A"
        if os.path.exists(log_file):
            with open(log_file, encoding="utf-8", errors="ignore") as f:
                lines = [line for line in f.readlines() if "* Acc@1" in line]
                if lines:
                    ptq_result = search_vision_top1(lines[0])
                    if len(lines) > 1:
                        qat_result = search_vision_top1(lines[-1])
        df.at[model_name, "ptq"] = ptq_result
        df.at[model_name, "qat"] = qat_result
    return df


def is_valid_number(value):
    """
    Check if a value can be converted to decimal.
    """
    if value in ["N/A", ""]:
        return False
    try:
        decimal.Decimal(str(value))
        return True
    except (decimal.InvalidOperation, ValueError):
        return False


def compare_single_vision(base_val, current_val):
    """
    Compare current value with base value and return difference description.
    base_val: reference value (golden for PTQ, PTQ current for QAT)
    current_val: current test value
    """
    if base_val in ["N/A", ""] or current_val in ["N/A", ""]:
        return "ERROR"

    try:
        base_val = decimal.Decimal(str(base_val))
        current_val = decimal.Decimal(str(current_val))
    except (decimal.InvalidOperation, ValueError):
        return "ERROR"

    result = current_val - base_val
    if base_val == current_val:
        msg = "="
    elif base_val > current_val:
        msg = f"drops {abs(result):.4f}"
    elif base_val < current_val:
        msg = f"rise {result:.4f}"

    return msg


def _write_vision_merged_json(df_curr, model_list, quant_type_list, output_json_path):
    """
    Write vision accuracy results to a merged JSON file in the standard experiment
    report format. Entries with N/A results (test failures) have value = null.
    """
    data = []
    for model in model_list:
        for qtype in quant_type_list:
            raw = df_curr.at[model, qtype]
            value = None
            with contextlib.suppress(TypeError, ValueError):
                value = float(raw)

            data.append(
                {
                    "experiment": {
                        "name": f"{model}/{qtype}",
                        "model": model,
                        "settings": {
                            "quantization_scheme": qtype,
                            "quantization_algorithm": None,
                            "calibration_dataset_name": None,
                            "calibration_dataset_num_samples": None,
                            "calibration_dataset_sequence_length": None,
                            "calibration_dataset_batch_size": None,
                            "model_export_format": None,
                        },
                        "timestamp": None,
                    },
                    "metrics": [
                        {
                            "name": "Top-1 Accuracy",
                            "value": value,
                            "metadata": "" if value is not None else "FAILED - no result found",
                        }
                    ],
                    "metadata": {},
                }
            )

    result = {"version": 1, "data": data}
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"Vision merged JSON written to: {output_json_path}  ({len(data)} entries)")


def analyze_vision(log_dir, golden_csv_path, results_csv_path, overview_md, merged_json=None):
    """
    Analyze vision results: compare logs with golden values, save CSV, and write overview markdown.
    """
    df_gold = pd.read_csv(golden_csv_path, index_col=0)
    df_curr = get_vision_result(vision_model_list, vision_quant_type_list, log_dir)
    df_curr.to_csv(results_csv_path)

    result_rows, err_rows, diff_rows = [], [], []

    for model in vision_model_list:
        for qtype in vision_quant_type_list:
            golden_val = df_gold.at[model, qtype]
            curr_val = df_curr.at[model, qtype]

            if qtype == "ptq":
                base_val = golden_val
                comp_val = curr_val
                comp = compare_single_vision(base_val, comp_val)
                row = {"model": model, "type": qtype, "golden": golden_val, "current": curr_val, "diff": comp}
                result_rows.append(row)

                if comp == "ERROR":
                    err_rows.append(row)
                elif comp.startswith("drops"):
                    drop_value = float(comp.split(" ")[1])
                    if drop_value > 0.05:
                        err_rows.append(row)
                    else:
                        diff_rows.append(row)
                elif comp.startswith("rise") or comp != "=":
                    diff_rows.append(row)

            elif qtype == "qat":
                ptq_curr_val = df_curr.at[model, "ptq"]

                if not is_valid_number(ptq_curr_val):
                    comp = "ERROR"
                else:
                    try:
                        if model == "mobilenetv2":
                            base_val = decimal.Decimal(str(ptq_curr_val)) + decimal.Decimal("14")
                            comp_val = curr_val
                        else:
                            base_val = ptq_curr_val
                            comp_val = curr_val

                        comp = compare_single_vision(str(base_val), comp_val)
                    except (decimal.InvalidOperation, ValueError):
                        comp = "ERROR"
                row = {"model": model, "type": qtype, "golden": ptq_curr_val, "current": curr_val, "diff": comp}
                result_rows.append(row)

                if comp == "ERROR" or comp.startswith("drops"):
                    err_rows.append(row)

    # Write overview markdown
    with open(overview_md, "w", encoding="utf-8") as f:
        f.write("## Vision Failed Cases\n\n")
        if err_rows:
            df_err = pd.DataFrame(err_rows)
            f.write(df_err.to_markdown(index=False))
        f.write("\n\n## Vision Accuracy Differences\n\n")
        if diff_rows:
            df_diff = pd.DataFrame(diff_rows)
            f.write(df_diff.to_markdown(index=False))

    if merged_json:
        _write_vision_merged_json(df_curr, vision_model_list, vision_quant_type_list, merged_json)

    print(f"Vision Results CSV: {results_csv_path}")
    print(f"Vision Overview Markdown: {overview_md}")

    return {
        "results_df": pd.DataFrame(result_rows),
        "errors_df": pd.DataFrame(err_rows),
        "diffs_df": pd.DataFrame(diff_rows),
        "results_csv": results_csv_path,
        "overview_md": overview_md,
    }


# Helper function for external scripts
def analyze_vision_results(golden_csv, log_dir=".", output_prefix="vision", merged_json=None):
    """
    Wrapper function to generate CSV and markdown overview.
    """
    results_csv = f"{output_prefix}_results.csv"
    overview_md = f"{output_prefix}_overview.md"
    return analyze_vision(log_dir, golden_csv, results_csv, overview_md, merged_json=merged_json)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden_csv", type=str, required=True, help="Path to golden CSV file")
    parser.add_argument("--results_csv", type=str, required=True, help="Path to output results CSV file")
    parser.add_argument("--overview_md", type=str, required=True, help="Path to output overview markdown")
    parser.add_argument("--log_dir", type=str, default=".", help="Directory containing log files")
    parser.add_argument(
        "--merged_json", type=str, default=None, help="(Optional) Path to write merged vision experiment report JSON"
    )
    args = parser.parse_args()

    analyze_vision(args.log_dir, args.golden_csv, args.results_csv, args.overview_md, merged_json=args.merged_json)
