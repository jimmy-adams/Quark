#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import argparse
import csv
import os
import re

import yaml


# Extract the value of --quant_algo from a base_params string. Used only as a
# fallback for matrices that still embed the algorithm inline instead of the
# first-class `quant_algo` field.
def _parse_quant_algo(base_params):
    if not base_params:
        return ""
    m = re.search(r"--quant_algo\s+(\S+)", base_params)
    return m.group(1) if m else ""


def _resolve_quant_algo(item):
    algo = str(item.get("quant_algo", "") or "").strip()
    if not algo:
        algo = _parse_quant_algo(item.get("base_params", ""))
    if algo.lower() == "none":
        algo = ""
    return algo


def generate_stage_csv(yaml_paths, csv_path):
    """
    Generate a CSV file for stages based on multiple YAML configuration files.
    Adds a column 'model_count' that counts the number of models in hf_models, quant_models, onnx_models, gguf_models.

    Args:
        yaml_paths (list): List of paths to YAML configuration files.
        csv_path (str): Path to the output CSV file.
    """

    config_dict = {}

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

        if not config or "include" not in config:
            print(f"Warning: YAML file {yaml_path} is empty or invalid, skipping...")
            continue

        for item in config["include"]:
            config_name = item.get("cfg_name", "")
            quant_scheme = item.get("quant_scheme", "")
            quant_algo = _resolve_quant_algo(item)
            base_params = item.get("base_params", "")
            export_format = item.get("export_format", "")
            model_name = item.get("model_name", "")

            # Key by the full (cfg, scheme, algo, base_params) tuple rather than
            # cfg_name alone: a single cfg_name can carry different schemes across
            # models (e.g. GPT-OSS uses uint4_wo_64 where others use uint4_wo_128),
            # so collapsing on cfg_name only would record the wrong scheme/algo for
            # those models.
            key = (config_name, quant_scheme, quant_algo, base_params)

            if key not in config_dict:
                config_dict[key] = {
                    "config_name": config_name,
                    "quant_scheme": quant_scheme,
                    "quant_algo": quant_algo,
                    "base_params": base_params,
                    "hf_models": [],
                    "quant_models": [],
                    "onnx_models": [],
                    "gguf_models": [],
                    "source_files": set(),
                }

            config_dict[key]["source_files"].add(os.path.basename(yaml_path))

            if model_name:
                if export_format == "hf_format":
                    config_dict[key]["hf_models"].append(model_name)
                elif export_format == "onnx":
                    config_dict[key]["onnx_models"].append(model_name)
                elif export_format == "gguf":
                    config_dict[key]["gguf_models"].append(model_name)
                else:
                    config_dict[key]["quant_models"].append(model_name)

            if "hf_models" in item and item["hf_models"]:
                config_dict[key]["hf_models"].extend(item["hf_models"])
            if "quant_models" in item and item["quant_models"]:
                config_dict[key]["quant_models"].extend(item["quant_models"])
            if "onnx_models" in item and item["onnx_models"]:
                config_dict[key]["onnx_models"].extend(item["onnx_models"])
            if "gguf_models" in item and item["gguf_models"]:
                config_dict[key]["gguf_models"].extend(item["gguf_models"])

    all_csv_data = []
    for config_data in config_dict.values():
        model_count = (
            len(config_data["hf_models"])
            + len(config_data["quant_models"])
            + len(config_data["onnx_models"])
            + len(config_data["gguf_models"])
        )

        source_files = ",".join(sorted(config_data["source_files"]))

        all_csv_data.append(
            {
                "config_name": config_data["config_name"],
                "quant_scheme": config_data["quant_scheme"],
                "quant_algo": config_data["quant_algo"],
                "base_params": config_data["base_params"],
                "hf_models": ",".join(config_data["hf_models"]) if config_data["hf_models"] else "",
                "quant_models": ",".join(config_data["quant_models"]) if config_data["quant_models"] else "",
                "onnx_models": ",".join(config_data["onnx_models"]) if config_data["onnx_models"] else "",
                "gguf_models": ",".join(config_data["gguf_models"]) if config_data["gguf_models"] else "",
                "model_count": model_count,
                "source_file": source_files,
            }
        )

    # Write CSV - always overwrite with fresh data
    with open(csv_path, "w", newline="") as csvfile:
        fieldnames = [
            "config_name",
            "quant_scheme",
            "quant_algo",
            "base_params",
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
        source_files = row["source_file"].split(",")
        for source_file in source_files:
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
