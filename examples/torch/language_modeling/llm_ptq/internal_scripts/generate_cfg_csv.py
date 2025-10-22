#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import argparse
import csv

import yaml


def generate_stage_csv(yaml_path, csv_path):
    """
    Generate a CSV file for stages based on a YAML configuration file.
    Adds a column 'model_count' that counts the number of models in hf_models, quant_models, onnx_models, gguf_models.

    Args:
        yaml_path (str): Path to the YAML configuration file.
        csv_path (str): Path to the output CSV file.
    """
    # Load YAML file
    with open(yaml_path) as f:
        # ignore commented lines by pre-processing
        yaml_str = "".join([line for line in f if not line.strip().startswith("#")])
        config = yaml.safe_load(yaml_str)

    # Prepare CSV data
    csv_data = []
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

        csv_data.append(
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
            }
        )

    # Write CSV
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
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in csv_data:
            writer.writerow(row)

    print(f"CSV file generated: {csv_path}")


# ----------------------------
# Example usage
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--yaml", type=str, required=True, help="Path to the YAML file")
    parser.add_argument("--csv", type=str, required=True, help="Path to output CSV file")
    args = parser.parse_args()

    yaml_path = args.yaml
    csv_path = args.csv

    generate_stage_csv(yaml_path, csv_path)
