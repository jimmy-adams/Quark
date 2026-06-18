#!/usr/bin/env python3
#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Selects Docker image:tag based on environment versions with optional hard filters.

This script implements dynamic Docker image selection with specificity-based matching.
- Public images (like rocm/pytorch) are prioritized over private images (like amd_quark)
- When multiple candidates exist, the most specific match is selected
- If multiple candidates have the same specificity and public/private status, an error is raised
- Registry URLs are included in the selection (e.g., docker.io, xcoartifactory.xilinx.com/uai-docker-local)

Requirements:
    - Python 3.x
    - PyYAML: pip install pyyaml

Usage:
    python select_docker_image.py \
        --accelerator-version rocm-7.2 \
        --os-version ubuntu-22.04 \
        --python-version 3.13 \
        --pytorch-version 2.11.0 \
        [--onnxruntime-version 1.23.2] \
        [--transformers-version 5.2.0] \
        [--image-name IMAGE_NAME] \
        [--vllm-version VLLM_VERSION] \
        [--output-format image_tag|image|tag|json]

Examples:
    # Get full image:tag (with registry if not docker.io)
    python select_docker_image.py --accelerator-version rocm-7.1 --os-version ubuntu-22.04 --python-version 3.13 --pytorch-version 2.10.0 --onnxruntime-version 1.23.2
    # Output: xcoartifactory.xilinx.com/uai-docker-local/amd_quark:latest-rocm7.1-base-py3.13-torch2.10.0-onnxruntime1.23.2-ubuntu22.04

    # Get JSON output with registry and public/private flag
    python select_docker_image.py --accelerator-version rocm-7.1 --os-version ubuntu-22.04 --python-version 3.13 --pytorch-version 2.10.0 --onnxruntime-version 1.23.2 --output-format json
    # Output: (json format)
{
  "registry": "xcoartifactory.xilinx.com/uai-docker-local",
  "image": "amd_quark",
  "tag": "latest-rocm7.1-base-py3.13-torch2.10.0-onnxruntime1.23.2-ubuntu22.04",
  "image_tag": "amd_quark:latest-rocm7.1-base-py3.13-torch2.10.0-onnxruntime1.23.2-ubuntu22.04",
  "full_image_tag": "xcoartifactory.xilinx.com/uai-docker-local/amd_quark:latest-rocm7.1-base-py3.13-torch2.10.0-onnxruntime1.23.2-ubuntu22.04",
  "is_public": false
}
"""

# Keep annotations lazy so PEP 604 unions (str | None) and builtin generics
# (list[str]) don't fail to import under the older host Python (e.g. 3.8 on the
# Ubuntu 20.04 build runners) that runs this helper outside the build container.
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any

# Setup logging first
log_level = os.environ.get("LOG_LEVEL", "INFO").upper()
logger = logging.getLogger(__name__)
logging.basicConfig(level=log_level, format="%(levelname)s: %(message)s")

# Try to import yaml
try:
    import yaml
except ImportError:
    logger.error("PyYAML is required. Install it with: pip install pyyaml")
    sys.exit(1)

# Path to the mapping file
# The mapping file is located in .github/config/select_docker_image/
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.join(SCRIPT_DIR, "../../../")
DOCKER_IMAGE_MAPPING_YAML = os.path.join(REPO_ROOT, ".github/config/select_docker_image/docker_image_mapping.yaml")


def _parse_version_list(value: str | None) -> list[str]:
    """Parse comma-separated version string into list of trimmed versions.

    Args:
        value: Comma-separated string like "3.13, 3.12, 3.11" or single "3.13"

    Returns:
        List of version strings, e.g. ["3.13", "3.12", "3.11"]
    """
    if not value:
        return []
    return [v.strip() for v in str(value).split(",") if v.strip()]


def _os_version_for_tag(os_version: str) -> str:
    """Convert os_version to tag format (e.g., ubuntu-22.04 -> ubuntu22.04)."""
    return os_version.replace("-", "") if os_version else ""


_TAG_PLACEHOLDERS = ("<python_version>", "<pytorch_version>", "<onnxruntime_version>", "<os_version>")


def _tag_has_placeholders(tag: str) -> bool:
    """Check if tag contains any template placeholders."""
    return any(ph in tag for ph in _TAG_PLACEHOLDERS)


def _expand_tag(entry: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand an entry into concrete mapping entries.

    Uses unified 'tag' field:

    - If tag contains placeholders (<python_version>, etc.) and version fields have multiple
      values: expand into multiple concrete entries.
      Example:
      tag: "latest-rocm7.1-base-py<python_version>-torch<pytorch_version>-onnxruntime<onnxruntime_version>-<os_version>"
      will expand into a list of multiple entries like:
      - latest-rocm7.1-base-py3.13-torch2.10.0-onnxruntime1.23.2-ubuntu22.04
      - latest-rocm7.1-base-py3.12-torch2.10.0-onnxruntime1.23.2-ubuntu22.04
      - latest-rocm7.1-base-py3.11-torch2.10.0-onnxruntime1.23.2-ubuntu22.04

    - If tag has no placeholders: use as-is (single entry).
      Example:
      tag: "latest-rocm7.1-base-ubuntu22.04"
      will expand into a list with a single entry like:
      - latest-rocm7.1-base-ubuntu22.04

    Returns:
        List of concrete entries, each with resolved 'tag'.
    """
    tag_str = entry.get("tag")
    if not tag_str:
        logger.error("Entry must have 'tag' field!")
        sys.exit(1)

    if not _tag_has_placeholders(tag_str):
        return [dict(entry)]

    py_list = _parse_version_list(entry.get("python_version"))
    torch_list = _parse_version_list(entry.get("pytorch_version"))
    ort_list = _parse_version_list(entry.get("onnxruntime_version"))
    os_list = _parse_version_list(entry.get("os_version"))

    if not py_list:
        py_list = [str(entry.get("python_version", ""))]
    if not torch_list:
        torch_list = [str(entry.get("pytorch_version", ""))]
    if not ort_list:
        ort_list = [str(entry.get("onnxruntime_version", ""))]
    if not os_list:
        os_list = [str(entry.get("os_version", ""))]

    result = []
    for py in py_list:
        for torch in torch_list:
            for ort in ort_list:
                if ort == "" and "onnxruntime" in tag_str:
                    continue
                for os_version in os_list:
                    os_for_tag = _os_version_for_tag(os_version)
                    concrete = dict(entry)
                    concrete["python_version"] = py
                    concrete["pytorch_version"] = torch
                    concrete["onnxruntime_version"] = ort if ort else None
                    concrete["os_version"] = os_version
                    resolved_tag = tag_str.replace("<python_version>", py)
                    resolved_tag = resolved_tag.replace("<pytorch_version>", torch)
                    resolved_tag = resolved_tag.replace("<onnxruntime_version>", ort)
                    resolved_tag = resolved_tag.replace("<os_version>", os_for_tag)
                    concrete["tag"] = resolved_tag
                    result.append(concrete)
    return result


def load_mapping() -> dict[str, Any]:
    """Load the Docker image mapping from YAML file.

    Reads and parses the docker_image_mapping.yaml file located in
    .github/config/select_docker_image/. Uses unified 'tag' field:
    - Template: tag contains placeholders (<python_version>, etc.) and version
      fields are comma-separated lists; expanded into concrete entries.
    - Single: tag has no placeholders; used as-is (special case of expansion).

    Returns:
        Dictionary containing the parsed YAML mapping data with 'mappings' key
        (all templates expanded to concrete entries)

    Raises:
        SystemExit: If the mapping file is not found or contains invalid YAML,
            the script exits with a non-zero status code.
    """
    try:
        with open(DOCKER_IMAGE_MAPPING_YAML) as f:
            data = yaml.safe_load(f)
    except FileNotFoundError:
        logger.error(f"Mapping file not found: {DOCKER_IMAGE_MAPPING_YAML}")
        sys.exit(1)
    except yaml.YAMLError as e:
        logger.error(f"Invalid YAML in mapping file: {e}")
        sys.exit(1)

    # Expand entries: tag with placeholders -> multiple concrete entries; single tag -> as-is
    raw_mappings = data.get("mappings", [])
    expanded = []
    for entry in raw_mappings:
        expanded.extend(_expand_tag(entry))
    data["mappings"] = expanded
    return data


def normalize_accelerator_version(accelerator_version: str) -> str:
    """Normalize accelerator version format for consistent comparison.

    Converts accelerator version to lowercase and removes leading/trailing whitespace.
    This ensures consistent matching regardless of input case or spacing.

    Args:
        accelerator_version: Accelerator version string (e.g., 'rocm-7.1', 'rocm-7.2', 'cuda-11.8.0', 'cpu')

    Returns:
        Normalized accelerator version string (lowercase, trimmed)

    Example:
        >>> normalize_accelerator_version("ROCM-7.1")
        'rocm-7.1'
        >>> normalize_accelerator_version("  cpu  ")
        'cpu'
    """
    return accelerator_version.lower().strip()


def normalize_version(version: str) -> str | None:
    """Normalize version string for consistent comparison.

    Removes leading/trailing whitespace from version strings. If the input
    is None or empty, returns None.

    Args:
        version: Version string (e.g., '3.13', ' 2.10.0 ', None)

    Returns:
        Normalized version string (trimmed), or None if input is None/empty

    Example:
        >>> normalize_version(" 3.13 ")
        '3.13'
        >>> normalize_version(None)
        None
        >>> normalize_version("")
        None
    """
    return version.strip() if version else None


def calculate_specificity(
    entry: dict[str, Any],
    accelerator_version: str,
    os_version: str,
    python_version: str,
    pytorch_version: str,
    onnxruntime_version: str | None = None,
    transformers_version: str | None = None,
    image_name: str | None = None,
    vllm_version: str | None = None,
) -> int:
    """Calculate specificity score for a mapping entry.

    Specificity is the number of fields that match exactly. Higher specificity = more specific match.

    Matching rules:
    - Required fields (accelerator_version, os_version, python_version, pytorch_version) must match exactly
    - Optional fields (onnxruntime_version, transformers_version):
      * If NOT specified in input: ignored (not checked, don't affect matching)
      * If specified in input: must match exactly (if entry has a value, it must match; if entry is null, matches but doesn't increase specificity)
    - image_name:
      * If NOT specified in input: ignored
      * If specified in input: entry must define the same value (hard match)
    - vllm_version:
      * If NOT specified in input: ignored
      * If specified in input: entry must define the same value (hard match)

    Args:
        entry: Mapping entry to evaluate
        accelerator_version: Accelerator version to match
        os_version: OS version to match
        python_version: Python version to match
        pytorch_version: PyTorch version to match
        onnxruntime_version: Optional ONNX Runtime version to match (if None, ignored)
        transformers_version: Optional Transformers version to match (if None, ignored)
        image_name: Optional image name to match (if None, ignored)
        vllm_version: Optional vLLM version to match (if None, ignored)
    Returns:
        Specificity score (number of matching fields), or -1 if match is invalid
    """
    specificity = 0
    # Required fields (must match)
    if normalize_accelerator_version(entry.get("accelerator_version", "")) == normalize_accelerator_version(
        accelerator_version
    ):
        specificity += 1
    else:
        return -1  # Invalid match

    if normalize_version(entry.get("os_version", "")) == normalize_version(os_version):
        specificity += 1
    else:
        return -1  # Invalid match

    if normalize_version(entry.get("python_version", "")) == normalize_version(python_version):
        specificity += 1
    else:
        return -1  # Invalid match

    if normalize_version(entry.get("pytorch_version", "")) == normalize_version(pytorch_version):
        specificity += 1
    else:
        return -1  # Invalid match

    # Optional fields: if specified in input, they must match exactly
    # If not specified in input, they are ignored (not considered for matching)

    # ONNX Runtime version
    if onnxruntime_version is not None:
        # Optional parameter IS specified - must match exactly
        entry_onnxruntime = entry.get("onnxruntime_version")
        if entry_onnxruntime is None:
            # Entry doesn't specify ONNX Runtime version - matches any (but doesn't increase specificity)
            specificity += 0
        else:
            # Entry specifies ONNX Runtime version - must match exactly
            if normalize_version(entry_onnxruntime) == normalize_version(onnxruntime_version):
                specificity += 1  # Match increases specificity
            else:
                return -1  # Mismatch - invalid match
    # else: onnxruntime_version is None - not specified, so ignore it (don't check, don't add to specificity)

    # Transformers version
    if transformers_version is not None:
        # Optional parameter IS specified - must match exactly
        entry_transformers = entry.get("transformers_version")
        if entry_transformers is None:
            # Entry doesn't specify Transformers version - matches any (but doesn't increase specificity)
            specificity += 0
        else:
            # Entry specifies Transformers version - must match exactly
            if normalize_version(entry_transformers) == normalize_version(transformers_version):
                specificity += 1  # Match increases specificity
            else:
                return -1  # Mismatch - invalid match
    # else: transformers_version is None - not specified, so ignore it (don't check, don't add to specificity)

    # image_name: strict when specified
    if image_name is not None:
        entry_image_name = entry.get("image_name")
        if entry_image_name is None or str(entry_image_name).strip() != image_name.strip():
            return -1
        specificity += 1

    # vLLM version: strict when specified
    if vllm_version is not None:
        entry_vllm_version = normalize_version(entry.get("vllm_version"))
        if entry_vllm_version is None or entry_vllm_version != normalize_version(vllm_version):
            return -1
        specificity += 1

    return specificity


def match_mapping(
    mapping: dict[str, Any],
    accelerator_version: str,
    os_version: str,
    python_version: str,
    pytorch_version: str,
    onnxruntime_version: str | None = None,
    transformers_version: str | None = None,
    image_name: str | None = None,
    vllm_version: str | None = None,
) -> dict[str, Any] | None:
    """Find the best matching Docker image mapping.

    Selection logic:
    1. Filter entries that match required fields (accelerator_version, os_version, python_version, pytorch_version)
    2. For optional fields (onnxruntime_version, transformers_version, vllm_version, image_name):
       - If NOT specified in input: ignored (not checked)
       - If specified in input: must match exactly (entry value must match, or entry can be null)
    3. Calculate specificity for each matching entry (more optional fields matched = higher specificity)
    4. Group by specificity
    5. Prefer public images over private images
    6. If multiple candidates have same specificity and same public/private status, raise error

    Args:
        mapping: The loaded mapping configuration
        accelerator_version: Accelerator version (e.g., 'rocm-7.1', 'rocm-7.2', 'cuda-11.8.0', 'cpu')
        os_version: OS version (e.g., 'ubuntu-22.04')
        python_version: Python version (e.g., '3.13')
        pytorch_version: PyTorch version (e.g., '2.10.0')
        onnxruntime_version: Optional ONNX Runtime version
        transformers_version: Optional Transformers version
        image_name: Image name (e.g., 'vllm/vllm-openai-rocm:v0.14.0')
        vllm_version: vLLM version (e.g., '0.11.2')
    Returns:
        The best matching mapping entry, or None if no match found

    Raises:
        ValueError: If multiple candidates have the same specificity and public/private status
    """
    mappings = mapping.get("mappings", [])
    if not mappings:
        logger.warning("No mappings found in configuration file")
        return None

    # Normalize inputs
    accelerator_version = normalize_accelerator_version(accelerator_version)
    os_version = normalize_version(os_version)
    python_version = normalize_version(python_version)
    pytorch_version = normalize_version(pytorch_version)
    onnxruntime_version = normalize_version(onnxruntime_version) if onnxruntime_version else None
    transformers_version = normalize_version(transformers_version) if transformers_version else None
    image_name = image_name.strip() if image_name else None
    vllm_version = normalize_version(vllm_version) if vllm_version else None
    # Calculate specificity for each entry
    candidates = []
    for entry in mappings:
        specificity = calculate_specificity(
            entry,
            accelerator_version,
            os_version,
            python_version,
            pytorch_version,
            onnxruntime_version,
            transformers_version,
            image_name,
            vllm_version,
        )

        if specificity == -1:  # With any mismatch, the entry is skipped
            continue

        if specificity >= 4:  # Match successfully, must match at least the 4 required fields
            is_public = entry.get("is_public", False)
            candidates.append((specificity, is_public, entry))

    if not candidates:
        # No candidates found - this will be handled by select_docker_image
        return None

    # Sort by specificity (descending), then by is_public (True first = public preferred)
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)

    # Get the highest specificity
    max_specificity = candidates[0][0]

    # Filter to only candidates with max specificity
    best_candidates = [c for c in candidates if c[0] == max_specificity]

    # Prefer public images
    public_candidates = [c for c in best_candidates if c[1]]  # is_public == True
    private_candidates = [c for c in best_candidates if not c[1]]  # is_public == False

    if public_candidates:
        if len(public_candidates) > 1:
            # Multiple public candidates with same specificity - error
            candidate_info = [
                f"{c[2].get('registry', 'unknown')}/{c[2].get('image', 'unknown')}:{c[2].get('tag', 'unknown')}"
                for c in public_candidates
            ]
            error_msg = (
                f"Multiple public Docker image candidates found with same specificity ({max_specificity}):\n"
                + "\n".join(f"  - {info}" for info in candidate_info)
                + "\n\nPlease update .github/config/select_docker_image/docker_image_mapping.yaml to resolve ambiguity."
            )
            logger.error(error_msg)
            raise ValueError(error_msg)
        return public_candidates[0][2]

    if private_candidates:
        if len(private_candidates) > 1:
            # Multiple private candidates with same specificity - error
            candidate_info = [
                f"{c[2].get('registry', 'unknown')}/{c[2].get('image', 'unknown')}:{c[2].get('tag', 'unknown')}"
                for c in private_candidates
            ]
            error_msg = (
                f"Multiple private Docker image candidates found with same specificity ({max_specificity}):\n"
                + "\n".join(f"  - {info}" for info in candidate_info)
                + "\n\nPlease update .github/config/select_docker_image/docker_image_mapping.yaml to resolve ambiguity."
            )
            logger.error(error_msg)
            raise ValueError(error_msg)
        return private_candidates[0][2]

    return None


def select_docker_image(
    accelerator_version: str,
    os_version: str,
    python_version: str,
    pytorch_version: str,
    onnxruntime_version: str | None = None,
    transformers_version: str | None = None,
    image_name: str | None = None,
    vllm_version: str | None = None,
) -> tuple[str, str, str, bool]:
    """Select Docker image:tag based on the provided parameters.

    An exact match must be found in the mapping. image_name and vllm_version are optional hard filters.

    Args:
        accelerator_version: Accelerator version (e.g., 'rocm-7.1', 'rocm-7.2', 'cuda-11.8.0', 'cpu')
        os_version: OS version (e.g., 'ubuntu-22.04')
        python_version: Python version (e.g., '3.13')
        pytorch_version: PyTorch version (e.g., '2.10.0')
        onnxruntime_version: Optional ONNX Runtime version
        transformers_version: Optional Transformers version
        image_name: Optional image selector hard filter
        vllm_version: Optional vLLM version hard filter

    Returns:
        Tuple of (registry, image, tag, is_public)

    Raises:
        ValueError: If no exact match is found, or if multiple candidates have the same specificity and public/private status
    """
    mapping = load_mapping()
    try:
        match = match_mapping(
            mapping,
            accelerator_version,
            os_version,
            python_version,
            pytorch_version,
            onnxruntime_version,
            transformers_version,
            image_name,
            vllm_version,
        )
    except ValueError:
        # Re-raise ValueError from match_mapping (ambiguous candidates or no match)
        raise

    if match:
        registry = match.get("registry", "docker.io")
        image = match.get("image")
        tag = match.get("tag")
        is_public = match.get("is_public", False)
        if image and tag:
            logger.info(f"Found matching image: {registry}/{image}:{tag} (public: {is_public})")
            return (registry, image, tag, is_public)

    # No match found - raise error with clear message
    onnxruntime_str = f", onnxruntime_version={onnxruntime_version}" if onnxruntime_version else ""
    transformers_str = f", transformers_version={transformers_version}" if transformers_version else ""
    image_name_str = f", image_name={image_name}" if image_name else ""
    vllm_version_str = f", vllm_version={vllm_version}" if vllm_version else ""
    error_prefix = (
        f"No matching Docker image found for the specified parameters:\n"
        f"  accelerator_version={accelerator_version}\n"
        f"  os_version={os_version}\n"
        f"  python_version={python_version}\n"
        f"  pytorch_version={pytorch_version}{onnxruntime_str}{transformers_str}{image_name_str}{vllm_version_str}\n"
        "\n"
    )
    error_msg = (
        error_prefix
        + "Please add an appropriate mapping to .github/config/select_docker_image/docker_image_mapping.yaml for CI/CD to proceed."
    )
    # logger.error(error_msg)
    raise ValueError(error_msg)


def cli_parser() -> argparse.Namespace:
    """Parse command line arguments for the Docker image selection script.

    Defines and parses all command-line arguments required for selecting
    a Docker image based on version parameters.

    Returns:
        Parsed arguments namespace containing all input parameters

    Note:
        Required arguments: accelerator-version, os-version, python-version, pytorch-version
        Optional arguments: onnxruntime-version, transformers-version, vllm-version, image-name, output-format
    """
    parser = argparse.ArgumentParser(
        description="Select Docker image:tag based on accelerator version, OS, Python, PyTorch, ONNX Runtime, Transformers vLLM versions and Image preference."
    )
    parser.add_argument(
        "--accelerator-version",
        required=True,
        help="Accelerator version (e.g., 'rocm-7.1', 'rocm-7.2', 'cuda-11.8.0', 'cpu')",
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
        help="PyTorch version (e.g., '2.11.0')",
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
        help="Image name (e.g., 'vllm/vllm-openai-rocm:v0.14.0'). Optional.",
    )
    parser.add_argument(
        "--vllm-version",
        default=None,
        help="vLLM version (e.g., '0.11.2'). Optional.",
    )
    parser.add_argument(
        "--output-format",
        choices=["image_tag", "image", "tag", "json"],
        default="image_tag",
        help="Output format: 'image_tag' (default) outputs 'image:tag', 'image' outputs only image name, 'tag' outputs only tag, 'json' outputs JSON object",
    )

    return parser.parse_args()


def format_image_tag(registry: str, image: str, tag: str, include_registry: bool = True) -> str:
    """Format image:tag with optional registry prefix.

    Constructs a Docker image reference string. For docker.io (the default
    registry), the registry prefix is typically omitted. For other registries,
    the full path including registry is included.

    Args:
        registry: Registry URL (e.g., 'docker.io' or 'xcoartifactory.xilinx.com/uai-docker-local' or 'registry.amd.com')
        image: Image name (e.g., 'rocm/pytorch' or 'amd_quark')
        tag: Image tag (e.g., 'latest' or 'rocm7.1.1_ubuntu24.04_py3.12_pytorch_release_2.10.0')
        include_registry: Whether to include registry prefix in the output

    Returns:
        Formatted image:tag string
        - If include_registry=True and registry != 'docker.io': 'registry/image:tag'
        - Otherwise: 'image:tag'

    Example:
        >>> format_image_tag("docker.io", "rocm/pytorch", "tag1", True)
        'rocm/pytorch:tag1'
        >>> format_image_tag("xcoartifactory.xilinx.com/uai-docker-local", "amd_quark", "tag1", True)
        'xcoartifactory.xilinx.com/uai-docker-local/amd_quark:tag1'
    """
    if include_registry and registry and registry != "docker.io":
        # For those need to include the registry prefix (non-default registries), include the registry prefix
        return f"{registry}/{image}:{tag}"
    else:
        # For those don't need to include the registry prefix and docker.io (default registry), omit the registry prefix
        return f"{image}:{tag}"


def main():
    """Main entry point for the Docker image selection script.

    Parses command-line arguments, selects the appropriate Docker image
    based on the provided version parameters, and outputs the result in
    the requested format (image_tag, image, tag, or json).

    Raises:
        SystemExit: If no matching image is found or if ambiguous candidates
            exist, the script exits with a non-zero status code after printing
            an error message.
    """
    args = cli_parser()

    try:
        registry, image, tag, is_public = select_docker_image(
            accelerator_version=args.accelerator_version,
            os_version=args.os_version,
            python_version=args.python_version,
            pytorch_version=args.pytorch_version,
            onnxruntime_version=args.onnxruntime_version,
            transformers_version=args.transformers_version,
            image_name=args.image_name,
            vllm_version=args.vllm_version,
        )
    except ValueError as e:
        # Handle errors: ambiguous candidates or no match found
        logger.error(str(e))
        sys.exit(1)

    if args.output_format == "image_tag":
        # Include registry for non-default registries
        print(format_image_tag(registry, image, tag, include_registry=(registry != "docker.io")))
    elif args.output_format == "image":
        print(image)
    elif args.output_format == "tag":
        print(tag)
    elif args.output_format == "json":
        result = {
            "registry": registry,
            "image": image,
            "tag": tag,
            "image_tag": format_image_tag(registry, image, tag, include_registry=False),
            "full_image_tag": format_image_tag(registry, image, tag, include_registry=(registry != "docker.io")),
            "is_public": is_public,
        }
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
