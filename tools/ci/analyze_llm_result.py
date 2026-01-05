#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import argparse
import csv
import decimal
import os
import re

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
    th_inc = decimal.Decimal("0.0005")
    th_dec = decimal.Decimal("-0.0005")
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


def analyze_llm_results(config_csv, golden_csv, log_dir=".", output_prefix="llm", cli=False):
    results_csv = f"{output_prefix}_results.csv"
    overview_md = f"{output_prefix}_overview.md"
    return generate_results_csv(config_csv, results_csv, golden_csv, overview_md, log_dir, cli)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_csv", type=str, required=True, help="Path to stage/config CSV file")
    parser.add_argument("--results_csv", type=str, required=True, help="Path to output results CSV file")
    parser.add_argument("--golden_csv", type=str, required=True, help="Path to golden PPL CSV file")
    parser.add_argument("--overview_md", type=str, required=True, help="Path to output overview markdown")
    parser.add_argument("--log_dir", type=str, default=".", help="Directory containing log files")
    parser.add_argument("--cli", action="store_true", default="False", help="Generated via CLI call")
    args = parser.parse_args()

    generate_results_csv(args.config_csv, args.results_csv, args.golden_csv, args.overview_md, args.log_dir, args.cli)
