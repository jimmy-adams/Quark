#!/usr/bin/env python3
#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Select Docker image for CI/CD workflows and write outputs to GITHUB_OUTPUT.

This script wraps the select_docker_image.py script and writes the results
to GITHUB_OUTPUT in a format suitable for GitHub Actions workflows.
"""

import argparse
import json
import os
import subprocess
import sys


def main():
    """Main entry point for CI/CD Docker image selection.

    Parses command-line arguments, calls select_docker_image.py to select
    the appropriate Docker image, and writes the results to GITHUB_OUTPUT
    for use in GitHub Actions workflows.

    Raises:
        SystemExit: If select_docker_image.py fails or if GITHUB_OUTPUT
            is not set, the script exits with a non-zero status code.
    """
    parser = argparse.ArgumentParser(description="Select Docker image for CI/CD and write outputs to GITHUB_OUTPUT")
    parser.add_argument(
        "--accelerator-version",
        required=True,
        help="Accelerator version (e.g., 'rocm-7.1', 'rocm-6.4', 'cuda-11.8.0', 'cpu')",
    )
    parser.add_argument(
        "--os-version",
        required=True,
        help="OS version (e.g., 'ubuntu-22.04')",
    )
    parser.add_argument(
        "--python-version",
        required=True,
        help="Python version (e.g., '3.13')",
    )
    parser.add_argument(
        "--pytorch-version",
        required=True,
        help="PyTorch version (e.g., '2.10.0')",
    )
    parser.add_argument(
        "--onnxruntime-version",
        default=None,
        help="ONNX Runtime version (e.g., '1.23.2'). Optional.",
    )
    parser.add_argument(
        "--transformers-version",
        default=None,
        help="Transformers version (e.g., '5.2.0'). Optional.",
    )
    parser.add_argument(
        "--image-name",
        default=None,
        help="Optional image selector hard filter. If provided, matched entry must resolve to this image name.",
    )
    parser.add_argument(
        "--vllm-version",
        default=None,
        help="Optional vLLM version hard filter. If provided, matched entry must define and match this version.",
    )

    args = parser.parse_args()

    # Build command to call select_docker_image.py
    # We use JSON output format to get all image details in a structured format
    # This allows us to extract registry, image, tag, and public/private flag separately
    script_path = os.path.join(os.path.dirname(__file__), "select_docker_image.py")
    cmd = [
        sys.executable,
        script_path,
        "--accelerator-version",
        args.accelerator_version,
        "--os-version",
        args.os_version,
        "--python-version",
        args.python_version,
        "--pytorch-version",
        args.pytorch_version,
        "--output-format",
        "json",  # Use JSON format to get structured output
    ]

    # Add optional arguments only if they are provided
    # These are passed through to select_docker_image.py for more specific matching
    if args.onnxruntime_version:
        cmd.extend(["--onnxruntime-version", args.onnxruntime_version])
    if args.transformers_version:
        cmd.extend(["--transformers-version", args.transformers_version])
    if args.image_name:
        cmd.extend(["--image-name", args.image_name])
    if args.vllm_version:
        cmd.extend(["--vllm-version", args.vllm_version])

    # Call select_docker_image.py and capture JSON output
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        image_info = json.loads(result.stdout)
    except subprocess.CalledProcessError as e:
        # The select_docker_image.py script failed (e.g., no match found, ambiguous candidates)
        # Print error details and exit with failure status
        print(f"Error calling select_docker_image.py: {e}", file=sys.stderr)
        print(f"stderr: {e.stderr}", file=sys.stderr)
        sys.exit(1)
    except json.JSONDecodeError as e:
        # The output is not valid JSON (should not happen in normal operation)
        # This could indicate a bug in select_docker_image.py or unexpected output format
        print(f"Error parsing JSON output: {e}", file=sys.stderr)
        print(f"Output: {result.stdout}", file=sys.stderr)
        sys.exit(1)

    # Write outputs to GITHUB_OUTPUT for use in GitHub Actions workflows
    # GITHUB_OUTPUT is set by GitHub Actions and points to a file where step outputs are written
    # Each line follows the format: key=value
    github_output = os.environ.get("GITHUB_OUTPUT")
    if not github_output:
        print("Error: GITHUB_OUTPUT environment variable not set", file=sys.stderr)
        sys.exit(1)

    try:
        # Append outputs to GITHUB_OUTPUT file
        # These outputs can be accessed in subsequent workflow steps using:
        # ${{ steps.select-docker-image.outputs.registry }}
        # ${{ steps.select-docker-image.outputs.image }}
        # etc.
        with open(github_output, "a") as f:
            f.write(f"registry={image_info['registry']}\n")
            f.write(f"image={image_info['image']}\n")
            f.write(f"tag={image_info['tag']}\n")
            # Convert boolean to lowercase string for GitHub Actions compatibility
            f.write(f"is_public={str(image_info['is_public']).lower()}\n")
            f.write(f"full_image_tag={image_info['full_image_tag']}\n")
            f.write(f"image_tag={image_info['image_tag']}\n")
    except OSError as e:
        # Failed to write outputs - this is a fatal error as workflows depend on these outputs
        print(f"Error writing to GITHUB_OUTPUT: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
