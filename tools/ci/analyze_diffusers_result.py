#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import argparse
import csv
import json
import os
import pathlib
import re

import pandas as pd

# -----------------------------
# Diffusers model configurations (corresponding to the 7 models+configs actually run in run_regression.sh)
diffusers_models_configs = [
    "stabilityai/stable-diffusion-xl-base-1.0#float",
    "stabilityai/stable-diffusion-xl-base-1.0#w_int8_a_int8",
    "runwayml/stable-diffusion-v1-5#float",
    "runwayml/stable-diffusion-v1-5#w_fp8_a_fp8",
]


# -----------------------------
# Extract clip_score and fid from log
def extract_from_diffusers_log(log_file):
    clip_score_pattern = r"clip_score:\s*([\d.]+)"
    fid_pattern = r"fid:\s*([\d.]+)"

    if not os.path.exists(log_file):
        print(f"Diffusers run log {log_file} not found")
        return None, None

    try:
        with open(log_file, encoding="utf-8", errors="ignore") as f:
            log_content = f.read()
    except Exception as e:
        print(f"Error reading log file {log_file}: {e}")
        return None, None

    clip_score_match = re.search(clip_score_pattern, log_content)
    fid_match = re.search(fid_pattern, log_content)

    if not clip_score_match:
        print(f"Could not find clip_score in {log_file}")
        lines = log_content.split("\n")
        for i, line in enumerate(lines[-10:]):  # check last 10 lines for debugging
            if "clip" in line.lower() or "score" in line.lower():
                print(f"  Line {i}: {line}")

    if not fid_match:
        print(f"Could not find fid in {log_file}")
        lines = log_content.split("\n")
        for i, line in enumerate(lines[-10:]):  # check last 10 lines for debugging
            if "fid" in line.lower():
                print(f"  Line {i}: {line}")

    clip_score = round(float(clip_score_match.group(1)), 4) if clip_score_match else None
    fid = round(float(fid_match.group(1)), 4) if fid_match else None

    print(f"Extracted from {log_file}: clip_score={clip_score}, fid={fid}")
    return clip_score, fid


# -----------------------------
# Compare golden and current values
def compare_diffusers_values(golden_clip_score, golden_fid, curr_clip_score, curr_fid):
    if golden_clip_score is None or golden_fid is None or curr_clip_score is None or curr_fid is None:
        return "ERROR: Missing values"

    result = []

    if golden_fid != 0:  # avoid division by zero
        diff_fid_ratio = (curr_fid - golden_fid) / golden_fid
        if not (-0.01 <= diff_fid_ratio <= 0.01):
            result.append(f"fid {diff_fid_ratio:.4f}")

    if golden_clip_score != 0:  # avoid division by zero
        diff_cs_ratio = (curr_clip_score - golden_clip_score) / golden_clip_score
        if not (-0.01 <= diff_cs_ratio <= 0.01):
            result.append(f"clip_score {diff_cs_ratio:.4f}")

    return "; ".join(result) if result else "="


# -----------------------------
# Write diffusers results to a merged JSON file in the standard experiment report format.
# Entries with missing values (test failures) have value = null.
def _write_diffusers_merged_json(result_rows, output_json_path):
    data = []
    for row in result_rows:
        model = row["model"]
        config = row["config"]
        data.append(
            {
                "experiment": {
                    "name": f"{model}/{config}",
                    "model": model,
                    "settings": {
                        "quantization_scheme": config,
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
                        "name": "CLIP Score",
                        "value": row["current_clip_score"],
                        "metadata": "" if row["current_clip_score"] is not None else "FAILED - no result found",
                    },
                    {
                        "name": "FID",
                        "value": row["current_fid"],
                        "metadata": "" if row["current_fid"] is not None else "FAILED - no result found",
                    },
                ],
                "metadata": {},
            }
        )

    result = {"version": 1, "data": data}
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"Diffusers merged JSON written to: {output_json_path}  ({len(data)} entries)")


# -----------------------------
# Generate Diffusers results CSV and Markdown overview
def generate_diffusers_results(diffusers_golden_file, log_dir, output_csv, overview_md, merged_json=None):
    golden_file = pathlib.Path(diffusers_golden_file)

    try:
        df_gold = pd.read_csv(golden_file, index_col=0)
        print(f"Loaded golden data: {df_gold}")
    except Exception as e:
        print(f"Error loading golden CSV {diffusers_golden_file}: {e}")
        return None

    result_rows = []
    err_rows = []
    acc_diff_rows = []

    for mc in diffusers_models_configs:
        model, config = mc.split("#")
        # generate log filename by replacing '/' with '_' and appending config
        log_model_name = model.replace("/", "_")
        curr_file = pathlib.Path(f"{log_dir}/diffusers_{log_model_name}_{config}.log")
        print(f"Processing: {curr_file}")

        curr_clip_score, curr_fid = extract_from_diffusers_log(curr_file)

        try:
            golden_value = df_gold.at[model, config]
            if isinstance(golden_value, str):
                golden_value = json.loads(golden_value)
            golden_clip_score, golden_fid = golden_value
        except Exception as e:
            print(f"Error parsing golden data for {model}/{config}: {e}")
            golden_clip_score, golden_fid = None, None

        diff_result = compare_diffusers_values(golden_clip_score, golden_fid, curr_clip_score, curr_fid)

        row = {
            "model": model,
            "config": config,
            "golden_clip_score": golden_clip_score,
            "golden_fid": golden_fid,
            "current_clip_score": curr_clip_score,
            "current_fid": curr_fid,
            "diff": diff_result,
        }
        result_rows.append(row)

        if "ERROR" in diff_result:
            err_rows.append(row)
        elif diff_result != "=":
            acc_diff_rows.append(row)

    # write CSV
    fieldnames = ["model", "config", "golden_clip_score", "golden_fid", "current_clip_score", "current_fid", "diff"]
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in result_rows:
            writer.writerow(r)

    # write Markdown summary
    with open(overview_md, "w", encoding="utf-8") as f:
        f.write("## Diffusers Results Overview\n\n")
        if err_rows:
            df_err = pd.DataFrame(err_rows)
            f.write("### Errors\n")
            f.write(df_err.to_markdown(index=False))
            f.write("\n\n")
        if acc_diff_rows:
            df_diff = pd.DataFrame(acc_diff_rows)
            f.write("### Accuracy Differences\n")
            f.write(df_diff.to_markdown(index=False))
            f.write("\n")
        if not err_rows and not acc_diff_rows:
            f.write("All tests passed!\n")

    if merged_json:
        _write_diffusers_merged_json(result_rows, merged_json)

    print(f"Results CSV: {output_csv}")
    print(f"Overview Markdown: {overview_md}")

    return {
        "results_df": pd.DataFrame(result_rows),
        "errors_df": pd.DataFrame(err_rows),
        "diffs_df": pd.DataFrame(acc_diff_rows),
        "results_csv": output_csv,
        "overview_md": overview_md,
    }


# -----------------------------
# New function: callable by other scripts
def analyze_diffusers_results(golden_csv, log_dir=".", output_prefix="diffusers", merged_json=None):
    results_csv = f"{output_prefix}_results.csv"
    overview_md = f"{output_prefix}_overview.md"
    return generate_diffusers_results(golden_csv, log_dir, results_csv, overview_md, merged_json=merged_json)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze Diffusers results")
    parser.add_argument("--golden_csv", type=str, required=True, help="Path to golden CSV file")
    parser.add_argument("--log_dir", type=str, default=".", help="Directory containing diffusers logs")
    parser.add_argument("--output_csv", type=str, required=True, help="Path to output CSV file")
    parser.add_argument("--overview_md", type=str, required=True, help="Path to output overview markdown")
    parser.add_argument(
        "--merged_json", type=str, default=None, help="(Optional) Path to write merged diffusers experiment report JSON"
    )
    args = parser.parse_args()

    generate_diffusers_results(
        args.golden_csv, args.log_dir, args.output_csv, args.overview_md, merged_json=args.merged_json
    )
