#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import argparse
import csv
import os

import yaml


def generate_stage_csv(yaml_paths, csv_path):
    """
    Generate a CSV file for stages based on multiple YAML configuration files.
    Adds a column 'model_count' that counts the number of models in hf_models, quant_models, onnx_models, gguf_models.

    Args:
        yaml_paths (list): List of paths to YAML configuration files.
        csv_path (str): Path to the output CSV file.
    """
    all_csv_data = []

    for yaml_path in yaml_paths:
        # Check if YAML file exists
        if not os.path.exists(yaml_path):
            print(f"Warning: YAML file {yaml_path} does not exist, skipping...")
            continue

        print(f"Processing YAML file: {yaml_path}")

        # Load YAML file
        with open(yaml_path) as f:
            # ignore commented lines by pre-processing
            yaml_str = "".join([line for line in f if not line.strip().startswith("#")])
            config = yaml.safe_load(yaml_str)

        # Check if config is valid
        if not config:
            print(f"Warning: YAML file {yaml_path} is empty or invalid, skipping...")
            continue

        # Prepare CSV data for this YAML file
        for config_name, config_info in config.items():
            script_path = config_info.get("script_path", "")
            quant_scheme = config_info.get("quant_scheme", "")
            base_params = config_info.get("base_params", "")
            export_flag = config_info.get("export", False)
            hf_models = config_info.get("hf_models", [])
            quant_models = config_info.get("quant_models", [])
            onnx_models = config_info.get("onnx_models", [])
            gguf_models = config_info.get("gguf_models", [])

            # Count the total number of models across all model lists
            model_count = len(hf_models) + len(quant_models) + len(onnx_models) + len(gguf_models)

            all_csv_data.append(
                {
                    "config_name": config_name,
                    "script_path": script_path,
                    "quant_scheme": quant_scheme,
                    "base_params": base_params,
                    "export": export_flag,
                    "hf_models": ",".join(hf_models) if hf_models else "",
                    "quant_models": ",".join(quant_models) if quant_models else "",
                    "onnx_models": ",".join(onnx_models) if onnx_models else "",
                    "gguf_models": ",".join(gguf_models) if gguf_models else "",
                    "model_count": model_count,
                    "source_file": os.path.basename(yaml_path),  # Add source file info
                }
            )

    # Write CSV - always overwrite with fresh data
    with open(csv_path, "w", newline="") as csvfile:
        fieldnames = [
            "config_name",
            "script_path",
            "quant_scheme",
            "base_params",
            "export",
            "hf_models",
            "quant_models",
            "onnx_models",
            "gguf_models",
            "model_count",
            "source_file",
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for row in all_csv_data:
            writer.writerow(row)

    print(f"CSV file generated: {csv_path}")
    print(f"Processed {len(yaml_paths)} YAML file(s): {', '.join(yaml_paths)}")
    print(f"Total configuration entries: {len(all_csv_data)}")

    # Print summary by source file
    source_counts = {}
    for row in all_csv_data:
        source_file = row["source_file"]
        source_counts[source_file] = source_counts.get(source_file, 0) + 1

    for source_file, count in source_counts.items():
        print(f"  - {source_file}: {count} configurations")


# ----------------------------
# Example usage
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate CSV from one or more YAML configuration files")
    parser.add_argument(
        "--yaml",
        type=str,
        nargs="+",
        required=True,
        help="Path(s) to the YAML file(s). Multiple files can be specified.",
    )
    parser.add_argument(
        "--csv", type=str, required=True, help="Path to output CSV file (will overwrite if file exists)"
    )
    args = parser.parse_args()

    yaml_paths = args.yaml
    csv_path = args.csv

    generate_stage_csv(yaml_paths, csv_path)
