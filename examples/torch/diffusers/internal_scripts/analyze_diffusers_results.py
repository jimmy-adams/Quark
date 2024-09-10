#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import os
import csv
import argparse
import pandas as pd
from tabulate import tabulate

def check_file_exists(file_path, desc):
    if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
        raise FileNotFoundError(f"{desc} must exist and non-empty.")

def extract_values(log_file):
    values = {"clip_score": None, "fid": None}
    with open(log_file, 'r') as file:
        for line in file:
            if "clip_score:" in line:
                values["clip_score"] = round(float(line.split("clip_score:")[1].strip()), 4)
            if "fid:" in line:
                values["fid"] = round(float(line.split("fid:")[1].strip()), 4)
    if values["clip_score"] is None or values["fid"] is None:
        return "error", values
    return "extracted", values

def compare_values(extracted_values, golden_values):
    results = {}
    for key in extracted_values:
        if extracted_values[key] is None:
            results[key] = "not found"
        else:
            diff_ratio = abs(extracted_values[key] - golden_values[key]) / golden_values[key]
            if diff_ratio <= 0.01:
                results[key] = "1"
            else:
                results[key] = f"golden {golden_values[key]} current {extracted_values[key]} -> {diff_ratio:.4f}"
    return results

def generate_markdown(results):
    data = {
        "": ["clip_score", "fid"],
        "passed": ["", ""],
        "failed": ["", ""],
        "error": ["", ""]
    }

    for key, value in results.items():
        if value == "1":
            data["passed"][data[""].index(key)] = "1"
        elif value == "not found":
            data["error"][data[""].index(key)] = "not found"
        else:
            data["failed"][data[""].index(key)] = value

    df = pd.DataFrame(data)
    return tabulate(df, headers="keys", tablefmt="pipe", showindex=False)

def main():
    parser = argparse.ArgumentParser(description="Process log and golden files.")
    parser.add_argument("log_dir", type=str, help="Directory containing the log file.")
    parser.add_argument("output_dir", type=str, help="Directory to save the output.")
    parser.add_argument("golden_file", type=str, help="CSV file with golden values.")
    parser.add_argument("--export_csv", type=str, help="File path to export results to CSV.")
    args = parser.parse_args()

    # Check log_dir and log file
    check_file_exists(args.log_dir, "log_dir")
    log_file = os.path.join(args.log_dir, "diffuser_run.log")
    check_file_exists(log_file, "diffuser_run.log")

    # Extract values from log file
    status, extracted_values = extract_values(log_file)
    if status == "error":
        results = {key: "not found" for key in extracted_values}
    else:
        # Check golden file
        check_file_exists(args.golden_file, "golden_file")
        with open(args.golden_file, 'r') as file:
            reader = csv.DictReader(file)
            headers = reader.fieldnames
            golden_values = next(reader)
            golden_values = {k: round(float(v), 4) for k, v in golden_values.items()}

        # Compare values
        results = compare_values(extracted_values, golden_values)

    # Output results
    markdown_output = generate_markdown(results)
    print(markdown_output)

    # Create output_dir if it does not exist
    os.makedirs(args.output_dir, exist_ok=True)

    # Save markdown output to a file in the output_dir
    markdown_file_path = os.path.join(args.output_dir, "result.md")
    with open(markdown_file_path, 'w') as md_file:
        md_file.write(markdown_output)

    print(f"Markdown output saved to {markdown_file_path}")

    # Export to CSV if needed
    if args.export_csv:
        with open(args.export_csv, 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(headers)
            writer.writerow([extracted_values[header] for header in headers])

if __name__ == "__main__":
    main()
