#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Configuration parser for Docker image build specifications.

This module provides functions to parse and query the supported_images.json
configuration file, which defines supported combinations of:
- Operating systems and versions
- Accelerator types and versions (CPU, ROCm, CUDA)
- Image types (base, runtime, devel)
- Python, PyTorch, and ONNX Runtime versions

The module is used by manage_docker_image.py to validate build parameters
and determine appropriate Dockerfile templates and base images.
"""

import json
import logging
import os
import re

SUPPORTED_IMAGES_JSON = os.path.join(os.path.dirname(__file__), "supported_images.json")

logger = logging.getLogger(__name__)


def _load_config_json(name_only: str = False) -> dict[str, dict]:
    """Load and parse the supported images configuration JSON file.

    Args:
        name_only: If True, return only the OS names (keys). If False, return the full config dict.

    Returns:
        If name_only is True, returns dict_keys of OS names. Otherwise, returns the full
        configuration dictionary mapping OS names to their version configurations.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        json.JSONDecodeError: If the file contains invalid JSON.
    """
    logger.debug(f"Loading config JSON from: {SUPPORTED_IMAGES_JSON}")
    logger.debug(f"name_only parameter: {name_only}")
    try:
        with open(SUPPORTED_IMAGES_JSON) as f:
            supported_images = json.load(f)
            logger.debug(f"Successfully loaded JSON config with {len(supported_images)} OS entries")
            if name_only:
                logger.debug(f"Returning only OS names: {list(supported_images.keys())}")
                return supported_images.keys()
            return supported_images
    except FileNotFoundError:
        logger.error(f"Config file not found: {SUPPORTED_IMAGES_JSON}")
        raise
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse JSON config file: {e}")
        raise


def _list_accelerator_versions(os_name: str, os_version: str, accelerator: str) -> list[str]:
    """List all supported accelerator versions for a given OS and accelerator type.

    This is an internal helper function that extracts accelerator version keys from
    the configuration, validates their format, and returns them as a list.

    Args:
        os_name: Operating system name (e.g., 'ubuntu').
        os_version: Operating system version (e.g., '22.04').
        accelerator: Accelerator type ('cpu', 'rocm', or 'cuda').

    Returns:
        List of accelerator version strings. Empty string represents no version (for CPU).

    Raises:
        AssertionError: If OS name, OS version, or accelerator type is invalid.
        ValueError: If an accelerator version has an invalid format.
    """
    logger.debug(
        f"Listing accelerator versions for: os_name={os_name}, os_version={os_version}, accelerator={accelerator}"
    )
    data = _load_config_json()

    if os_name not in list(data.keys()):
        logger.error(f"Invalid base OS ({os_name}). Available OSes: {list(data.keys())}")
        raise AssertionError(f"Invalid base OS ({os_name}).")
    assert os_name in list(data.keys()), f"Invalid base OS ({os_name})."

    if os_version not in list(data[os_name].keys()):
        logger.error(f"Invalid OS version ({os_version}). Available versions: {list(data[os_name].keys())}")
        raise AssertionError(f"Invalid OS version ({os_version}).")
    assert os_version in list(data[os_name].keys()), f"Invalid OS version ({os_version})."

    if accelerator not in ("cpu", "rocm", "cuda"):
        logger.error(f"Invalid accelerator ({accelerator}). Must be one of: cpu, rocm, cuda")
        raise AssertionError(f"Invalid accelerator ({accelerator}).")
    assert accelerator in ("cpu", "rocm", "cuda"), f"Invalid accelerator ({accelerator})."

    # All keys inside {"os_name" : {"os_version" : "accelerator": { }}}
    accelerator_meta = set(data[os_name][os_version][accelerator].keys())
    logger.debug(f"Found accelerator metadata keys: {accelerator_meta}")
    # os_name.os_version.accelerator only has 3 types of keys: dockerfile, description and accelerator_version
    accelerator_meta.remove("dockerfile")
    accelerator_meta.remove("description")
    logger.debug(f"Accelerator versions after removing metadata: {accelerator_meta}")

    # Regex for versions with only numerical digits and dots.
    # It must start and end with a digit, and dots must be between digits.
    # ^\d+(\.\d+)*$
    #   ^        - start of string
    #   \d+      - one or more digits
    #   (\.\d+)* - zero or more occurrences of (a dot followed by one or more digits)
    #   $        - end of string
    numeric_dot_version_regex = r"^\d+(\.\d+)*$"

    for version in accelerator_meta:
        if version == "":
            #  cpu accelerator doesn't have version
            logger.debug("Skipping empty version (valid for cpu accelerator)")
            continue
        if re.fullmatch(numeric_dot_version_regex, version):
            logger.debug(f"Valid accelerator version format: {version}")
            continue
        else:
            logger.error(f"Invalid accelerator version format: {version}")
            raise ValueError(
                f"Invalid accelerator version ({version}). "
                "It must be an empty string or consist only of numerical digits and dots (e.g., '', '6.2', '6.3.4')."
            )
    if len(accelerator_meta) < 1:
        logger.error("Invalid accelerator metadata. There must be at least one accelerator version.")
        raise AssertionError("invalid accelerator metadata. There must be at least one accelerator version.")
    assert len(accelerator_meta) >= 1, "invalid accelerator metadata. There must be at least one accelerator version."
    result = list(accelerator_meta)
    logger.debug(f"Returning accelerator versions: {result}")
    return result


_IMAGE_TYPE_PLACEHOLDER = "<image_type>"


def _resolve_image_name(image_name: str, image_type: str) -> str:
    """Substitute ``<image_type>`` in a base-image template with the concrete type.

    Lets a single ``supported_images.json`` entry serve all of ``base``,
    ``runtime``, ``devel`` when the underlying registry images share a common
    naming pattern (e.g. ``nvidia/cuda:12.8.1-<image_type>-ubuntu22.04`` ->
    ``nvidia/cuda:12.8.1-{base,runtime,devel}-ubuntu22.04``). Entries without
    the placeholder pass through unchanged, so heterogeneous naming (e.g. the
    ROCm ``-complete`` suffix on devel only) keeps working as-is.
    """
    return image_name.replace(_IMAGE_TYPE_PLACEHOLDER, image_type)


def _split_name_from_version(name_with_version: str, empty_version_as_none: bool | None = False) -> list[str]:
    """Split a name-version string into separate name and version components.

    Args:
        name_with_version: String in format 'name-version' or just 'name' (e.g., 'ubuntu-22.04' or 'cpu').
        empty_version_as_none: If True and no version found, return None for version.
                              If False and no version found, return empty string for version.

    Returns:
        Tuple of (name, version). Version may be None, empty string, or the version string.
    """
    logger.debug(f"Splitting name from version: '{name_with_version}' (empty_version_as_none={empty_version_as_none})")
    meta = name_with_version.split("-")
    if len(meta) == 1:
        name, version = name_with_version, None if empty_version_as_none else ""
        logger.debug(f"No version found, returning: name='{name}', version={version}")
    else:
        name, version = meta[0], meta[1]
        logger.debug(f"Split result: name='{name}', version='{version}'")
    return name, version


def get_dockerfile(os_version: str, accelerator: str) -> str:
    """Returns the Dockerfile for the specified OS and accelerator pair

    Args:
        os_version: OS with version following the format name-version. E.g., `ubuntu-22.04`
        accelerator: Accelerator with version following the format name[-version]. E.g., `cpu` or `rocm-6.2.4`
    Returns:
        Dockerfile path for the specified OS and accelerator pair
    """
    logger.debug(f"Getting dockerfile for os_version={os_version}, accelerator={accelerator}")
    data = _load_config_json()
    accelerator_name, _ = _split_name_from_version(accelerator)
    os_name, os_version_split = _split_name_from_version(os_version)
    logger.debug(f"Parsed: os_name={os_name}, os_version={os_version_split}, accelerator_name={accelerator_name}")

    if os_name not in list(data.keys()):
        logger.error(f"Invalid base OS ({os_name}). Available: {list(data.keys())}")
        raise ValueError(f"Invalid base OS ({os_name}).")

    if os_version_split not in list(data[os_name].keys()):
        logger.error(f"Invalid OS version ({os_version_split}). Available: {list(data[os_name].keys())}")
        raise ValueError(f"Invalid OS version ({os_version_split}).")

    if accelerator_name not in list(data[os_name][os_version_split].keys()):
        logger.error(
            f"Invalid accelerator ({accelerator_name}). Available: {list(data[os_name][os_version_split].keys())}"
        )
        raise ValueError(f"Invalid accelerator ({accelerator_name}).")

    dockerfile_rel_path = data[os_name][os_version_split][accelerator_name]["dockerfile"]
    dockerfile_path = os.path.join(os.path.dirname(__file__), dockerfile_rel_path)
    logger.debug(f"Resolved dockerfile path: {dockerfile_path}")
    return dockerfile_path


def get_dockerfile_base_image(os_version: str, accelerator: str, image_type: str) -> str:
    """Returns the Docker base image for the specified OS, accelerator and image_type triple.

    Args:
        os_version: OS with version following the format name-version. E.g., `ubuntu-22.04`
        accelerator: Accelerator with version following the format name[-version]. E.g., `cpu` or `rocm-6.2.4`
        image_type: Image type. One of `base`, `runtime` or `devel`.
    Returns:
        Dockerfile path for the specified OS and accelerator pair
    """
    logger.debug(f"Getting base image for os_version={os_version}, accelerator={accelerator}, image_type={image_type}")
    data = _load_config_json()
    accelerator_name, accelerator_version = _split_name_from_version(accelerator)
    os_name, os_version_split = _split_name_from_version(os_version)
    logger.debug(
        f"Parsed: os_name={os_name}, os_version={os_version_split}, accelerator_name={accelerator_name}, accelerator_version={accelerator_version}"
    )

    if os_name not in list(data.keys()):
        logger.error(f"Invalid base OS ({os_name}). Available: {list(data.keys())}")
        raise AssertionError(f"Invalid base OS ({os_name}).")

    if os_version_split not in list(data[os_name].keys()):
        logger.error(f"Invalid OS version ({os_version_split}). Available: {list(data[os_name].keys())}")
        raise AssertionError(f"Invalid OS version ({os_version_split}).")

    if accelerator_name not in list(data[os_name][os_version_split].keys()):
        logger.error(
            f"Invalid accelerator ({accelerator_name}). Available: {list(data[os_name][os_version_split].keys())}"
        )
        raise AssertionError(f"Invalid accelerator ({accelerator_name}).")
    assert accelerator_name in list(data[os_name][os_version_split].keys()), (
        f"Invalid accelerator ({accelerator_name})."
    )

    available_versions = list(data[os_name][os_version_split][accelerator_name].keys())
    if accelerator_version not in available_versions:
        logger.error(f"Invalid accelerator version ({accelerator_version}). Available: {available_versions}")
        raise AssertionError(f"Invalid accelerator version ({accelerator_version}).")
    assert accelerator_version in available_versions, f"Invalid accelerator version ({accelerator_version})."

    if image_type not in ("base", "runtime", "devel"):
        logger.error(f"Invalid image_type ({image_type}). Must be one of: base, runtime, devel")
        raise AssertionError(f"Invalid image_type ({image_type}).")
    assert image_type in ("base", "runtime", "devel"), f"Invalid image_type ({image_type})."

    all_images = list(data[os_name][os_version_split][accelerator_name][accelerator_version].keys())
    logger.debug(f"Searching through {len(all_images)} base images: {all_images}")
    for image in all_images:
        image_types = set(data[os_name][os_version_split][accelerator_name][accelerator_version][image]["image_type"])
        logger.debug(f"Image '{image}' supports types: {image_types}")
        if image_type in image_types:
            resolved = _resolve_image_name(image, image_type)
            logger.debug(f"Found matching base image: {image} -> resolved: {resolved}")
            return resolved
    logger.error(
        f"No base image found for (os_version={os_version}, accelerator={accelerator}, image_type={image_type})"
    )
    raise RuntimeError("No base image found for the specified (os_version, accelerator, image_type) triple.")


def list_supported_accelerator_versions(os_version: str) -> list[str]:
    """List supported accelerator versions to build docker images for Quark compatible with the specified OS version.

    Args:
        os_version: OS version to filter the accelerators. E.g., `ubuntu-22.04`
    Returns:
        List of supported accelerator versions for the specified OS version.
    """
    logger.debug(f"Listing supported accelerator versions for os_version={os_version}")
    data = _load_config_json()
    os_name, os_version_split = _split_name_from_version(os_version, empty_version_as_none=True)
    logger.debug(f"Parsed: os_name={os_name}, os_version={os_version_split}")

    if os_name not in list(data.keys()):
        logger.error(f"Invalid OS name ({os_name}). Available: {list(data.keys())}")
        raise AssertionError(f"Invalid OS version ({os_version}).")
    assert os_name in list(data.keys()), f"Invalid OS version ({os_version})."

    if os_version_split not in list(data[os_name].keys()):
        logger.error(f"Invalid OS version ({os_version_split}). Available: {list(data[os_name].keys())}")
        raise AssertionError(f"Invalid OS version ({os_version_split}).")
    assert os_version_split in list(data[os_name].keys()), f"Invalid OS version ({os_version_split})."

    accelerator_names = list(data[os_name][os_version_split].keys())
    logger.debug(f"Found accelerator names: {accelerator_names}")
    supported_accelerator_version = []
    for name in accelerator_names:
        keys = _list_accelerator_versions(os_name, os_version_split, name)
        logger.debug(f"Accelerator '{name}' has versions: {keys}")
        for key in keys:
            if len(key) > 0:
                supported_accelerator_version.append(f"{name}-{key}")
            else:
                supported_accelerator_version.append(name)
    logger.debug(f"Returning supported accelerator versions: {supported_accelerator_version}")
    return supported_accelerator_version


def list_supported_image_type(os_version: str, accelerator_version: str) -> list[str]:
    """List supported image types for the specified OS and Accelerator.

    Args:
        os_version: OS version to filter the image types. E.g., `ubuntu-22.04`
        accelerator_version: Accelerator version to filter the image types. E.g., `rocm-6.3.4`
    Returns:
        List of supported image types for the specified arguments
    """
    logger.debug(
        f"Listing supported image types for os_version={os_version}, accelerator_version={accelerator_version}"
    )
    data = _load_config_json()
    os_name, os_version_split = _split_name_from_version(os_version)
    accelerator_name, accelerator_version_only = _split_name_from_version(accelerator_version)
    logger.debug(
        f"Parsed: os_name={os_name}, os_version={os_version_split}, accelerator_name={accelerator_name}, accelerator_version={accelerator_version_only}"
    )

    if os_name not in list(data.keys()):
        logger.error(f"Invalid OS name ({os_name}). Available: {list(data.keys())}")
        raise AssertionError(f"Invalid OS name ({os_name}).")
    assert os_name in list(data.keys()), f"Invalid OS name ({os_name})."

    if os_version_split not in list(data[os_name].keys()):
        logger.error(f"Invalid OS version ({os_version_split}). Available: {list(data[os_name].keys())}")
        raise AssertionError(f"Invalid OS version ({os_version_split}).")
    assert os_version_split in list(data[os_name].keys()), f"Invalid OS version ({os_version_split})."

    if accelerator_name not in list(data[os_name][os_version_split].keys()):
        logger.error(
            f"Invalid Accelerator name ({accelerator_name}). Available: {list(data[os_name][os_version_split].keys())}"
        )
        raise AssertionError(f"Invalid Accelerator name ({accelerator_name}).")
    assert accelerator_name in list(data[os_name][os_version_split].keys()), (
        f"Invalid Accelerator name ({accelerator_name})."
    )

    supported_accelerator_version = _list_accelerator_versions(os_name, os_version_split, accelerator_name)
    if accelerator_version_only not in supported_accelerator_version:
        logger.error(
            f"Invalid Accelerator version ({accelerator_version_only}). Available: {supported_accelerator_version}"
        )
        raise AssertionError(f"Invalid Accelerator version ({accelerator_version_only}).")
    assert accelerator_version_only in supported_accelerator_version, (
        f"Invalid Accelerator version ({accelerator_version_only})."
    )
    image_types = set()
    base_images = data[os_name][os_version_split][accelerator_name][accelerator_version_only]
    logger.debug(f"Scanning {len(base_images)} base images for image types")
    for _, base_image_meta in base_images.items():
        for name in base_image_meta["image_type"]:
            image_types.add(name)
    result = list(image_types)
    logger.debug(f"Found supported image types: {result}")
    return result


def list_supported_os() -> list[str]:
    """List all supported Operating Systems

    Note that this function does not take into account the accelerator version.
    """
    logger.debug("Listing all supported operating systems")
    data = _load_config_json()
    supported = []
    for os_name, os_version_meta in data.items():
        logger.debug(f"Processing OS: {os_name} with {len(os_version_meta)} versions")
        for os_version in os_version_meta:
            supported.append(f"{os_name}-{os_version}")
    logger.debug(f"Found {len(supported)} supported OS versions: {supported}")
    return supported


def _list_supported_base_image_properties(
    os_version: str, accelerator_version: str, image_type: str, property_name: str
) -> list[str]:
    """List supported values for a specific property (python, pytorch, onnxruntime) for a given configuration.

    This is an internal helper function used by list_supported_python, list_supported_pytorch,
    and list_supported_onnxruntime to extract property values from the configuration.

    Args:
        os_version: OS version (e.g., 'ubuntu-22.04').
        accelerator_version: Accelerator version (e.g., 'rocm-6.2.4').
        image_type: Image type ('base', 'runtime', or 'devel').
        property_name: Property to extract ('python', 'pytorch', or 'onnxruntime').

    Returns:
        List of supported property values (e.g., ['3.11', '3.12', '3.13'] for Python versions).
        Returns empty list if no matching base image is found.

    Raises:
        AssertionError: If OS version, accelerator version, or image type is invalid.
    """
    logger.debug(
        f"Listing supported {property_name} for os_version={os_version}, accelerator_version={accelerator_version}, image_type={image_type}"
    )
    data = _load_config_json()
    supported_os = list_supported_os()
    if os_version not in supported_os:
        logger.error(f"Invalid OS {os_version}. Supported OSes are {supported_os}.")
        raise AssertionError(f"Invalid OS {os_version}. Supported OSes are {supported_os}.")
    assert os_version in supported_os, f"Invalid OS {os_version}. Supported OSes are {supported_os}."

    supported_accelerator_versions = list_supported_accelerator_versions(os_version)
    if accelerator_version not in supported_accelerator_versions:
        logger.error(
            f"Invalid accelerator version {accelerator_version}. Supported versions are {supported_accelerator_versions}"
        )
        raise AssertionError(
            f"Invalid accelerator version {accelerator_version}. Supported versions are {supported_accelerator_versions}"
        )
    assert accelerator_version in supported_accelerator_versions, (
        f"Invalid accelerator version {accelerator_version}. Supported versions are {supported_accelerator_versions}"
    )
    supported_image_types = list_supported_image_type(os_version, accelerator_version)
    if image_type not in supported_image_types:
        logger.error(f"Invalid image_type {image_type}. Supported image_types are {supported_image_types}")
        raise AssertionError(f"Invalid image_type {image_type}. Supported image_types are {supported_image_types}")
    assert image_type in supported_image_types, (
        f"Invalid image_type {image_type}. Supported image_types are {supported_image_types}"
    )

    os_name, os_version_split = _split_name_from_version(os_version)
    accelerator_name, accelerator_version_split = _split_name_from_version(accelerator_version)
    logger.debug(
        f"Parsed: os_name={os_name}, os_version={os_version_split}, accelerator_name={accelerator_name}, accelerator_version={accelerator_version_split}"
    )

    all_base_image_meta = data[os_name][os_version_split][accelerator_name][accelerator_version_split].values()
    logger.debug(f"Searching through {len(list(all_base_image_meta))} base images for matching image_type")
    for base_image_meta in all_base_image_meta:
        if image_type in base_image_meta["image_type"]:
            result = list(base_image_meta[property_name])
            logger.debug(f"Found {len(result)} {property_name} values: {result}")
            return result
    logger.warning(f"No matching base image found for image_type={image_type}, returning empty list")
    return []


def list_supported_python(os_version: str, accelerator_version: str, image_type: str) -> list[str]:
    """List supported python versions for the specified OS, accelerator and image_type triple.

    Args:
        os_version: OS version to filter the python version. E.g., `ubuntu-22.04`
        accelerator_version: Accelerator version to filter the python version. E.g., `rocm-6.3.4`
        image_type: Image type to filter the python version. E.g., `runtime`
    Returns:
        List of supported python versions for the specified arguments
    """
    logger.debug("Listing supported Python versions")
    return _list_supported_base_image_properties(os_version, accelerator_version, image_type, "python")


def list_supported_pytorch(os_version: str, accelerator_version: str, image_type: str) -> list[str]:
    """List supported pytorch versions for the specified OS, accelerator and image_type triple.

    Args:
        os_version: OS version to filter the pytorch version. E.g., `ubuntu-22.04`
        accelerator_version: Accelerator version to filter the pytorch version. E.g., `rocm-6.3.4`
        image_type: Image type to filter the pytorch version. E.g., `runtime`
    Returns:
        List of supported pytorch versions for the specified arguments
    """
    logger.debug("Listing supported PyTorch versions")
    return _list_supported_base_image_properties(os_version, accelerator_version, image_type, "pytorch")


def list_supported_onnxruntime(os_version: str, accelerator_version: str, image_type: str) -> list[str]:
    """List supported ONNX Runtime versions for the specified OS, accelerator and image_type triple.

    Args:
        os_version: OS version to filter the pytorch version. E.g., `ubuntu-22.04`
        accelerator_version: Accelerator version to filter the pytorch version. E.g., `rocm-6.3.4`
        image_type: Image type to filter the pytorch version. E.g., `runtime`
    Returns:
        List of supported onnxruntime versions for the specified arguments
    """
    logger.debug("Listing supported ONNX Runtime versions")
    return _list_supported_base_image_properties(os_version, accelerator_version, image_type, "onnxruntime")


def list_supported_images() -> None:
    """List all supported base images to create Docker images for Quark

        This API can be used to help selecting proper versions of OS, Accelerator
        and Image type to produce Docker image for Quark.

        Example of the printed list of images:

    ```bash
        python manage_docker_image.py --list-supported-images

        ubuntu-22.04:
            Accelerator: cpu
                Image: ubuntu-22.04
                    Image type: devel, runtime, base
                    Python: 3.11, 3.12, 3.13
                    PyTorch: 2.7.1, 2.9.0
                    ONNX Runtime: 1.21.1, 1.22.2


            Accelerator: rocm 6.2.4
                Image: rocm/dev-ubuntu-22.04:6.2.4-complete
                    Image type: devel
                    Python: 3.11, 3.12, 3.13
                    PyTorch: 2.9.0
                    ONNX Runtime: 1.21.1, 1.22.2
                Image: rocm/dev-ubuntu-22.04:6.2.4
                    Image type: base, runtime
                    Python: 3.11, 3.12, 3.13
                    PyTorch: 2.9.0
                    ONNX Runtime: 1.21.1, 1.22.2
    ```
    """
    logger.info("Listing all supported images")
    data = _load_config_json()
    logger.debug(f"Processing {len(data)} OS entries")
    total_images = 0
    for os_name, os_version_meta in data.items():
        logger.debug(f"Processing OS: {os_name} with {len(os_version_meta)} versions")
        for os_version in os_version_meta:
            logger.debug(f"Processing OS version: {os_name}-{os_version}")
            print(f"{os_name}-{os_version}:")
            for accelerator_name in os_version_meta[os_version]:
                accelerator_versions = _list_accelerator_versions(os_name, os_version, accelerator_name)
                logger.debug(f"Found {len(accelerator_versions)} versions for accelerator {accelerator_name}")
                for accelerator_version in accelerator_versions:
                    print(f"   Accelerator: {accelerator_name} {accelerator_version}")
                    base_images = data[os_name][os_version][accelerator_name][accelerator_version]
                    logger.debug(f"Found {len(base_images)} base images for {accelerator_name} {accelerator_version}")
                    for base_image in base_images:
                        total_images += 1
                        logger.debug(f"Processing base image: {base_image}")
                        print(f"      Image: {base_image}")
                        print(
                            f"         Image type: {', '.join(data[os_name][os_version][accelerator_name][accelerator_version][base_image]['image_type'])}"
                        )
                        print(
                            f"         Python: {', '.join(data[os_name][os_version][accelerator_name][accelerator_version][base_image]['python'])}"
                        )
                        print(
                            f"         PyTorch: {', '.join(data[os_name][os_version][accelerator_name][accelerator_version][base_image]['pytorch'])}"
                        )
                        print(
                            f"         ONNX Runtime: {', '.join(data[os_name][os_version][accelerator_name][accelerator_version][base_image]['onnxruntime'])}"
                        )
                    print("")
    logger.info(f"Listed {total_images} total base images")


def list_remote_images(input_json: str):
    """List all images present in the remote docker registry specified through input_json

    Example of input_json:
        ```json
        {
        "path": "uai-docker-local/amd_quark/20250613-rocm6.2.4-base-py3.11-torch2.6.0-onnxruntime1.22.0-ubuntu22.04/manifest.json",
        "type": "file",
        "size": 2196,
        "created": "2025-06-12T19:16:54.042-06:00",
        "modified": "2025-06-12T19:16:54.031-06:00",
        "sha1": "39b117b9a49004c66b5dde41a373102427af9bba",
        "sha256": "770f504b06027cd9322108d116a009e7f514ae1198cd1e88694a87b2dc6cb7c6",
        "md5": "28d18fbc14fcd3ceb76e69ff3397e658",
        "props": {
        "artifactory.content-type": [
            "application/vnd.docker.distribution.manifest.v2+json"
        ],
        "docker.label.maintainer": [
            "dl.mlsedevops@amd.com"
        ],
        "docker.label.org.opencontainers.image.ref.name": [
            "ubuntu"
        ],
        "docker.label.org.opencontainers.image.version": [
            "22.04"
        ],
        "docker.manifest": [
            "20250613-rocm6.2.4-base-py3.11-torch2.6.0-onnxruntime1.22.0-ubuntu22.04"
        ],
        "docker.manifest.digest": [
            "sha256:770f504b06027cd9322108d116a009e7f514ae1198cd1e88694a87b2dc6cb7c6"
        ],
        "docker.manifest.type": [
            "application/vnd.docker.distribution.manifest.v2+json"
        ],
        "docker.repoName": [
            "amd_quark"
        ],
        "oci.artifact.type": [
            "application/vnd.docker.container.image.v1+json"
        ],
        "sha256": [
            "770f504b06027cd9322108d116a009e7f514ae1198cd1e88694a87b2dc6cb7c6"
        ]
        }
    }
    ```
    """
    logger.debug("Parsing remote images JSON")
    try:
        images_json = json.loads(input_json)
        logger.debug(f"Parsed JSON with {len(images_json)} image entries")
        print("Remote images found in the registry:")
        for image_meta in images_json:
            image_path = image_meta["path"].replace("/manifest.json", "")
            logger.debug(f"Found remote image: {image_path}")
            print(f"\t{image_path}")
        logger.info(f"Listed {len(images_json)} remote images")
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse input JSON: {e}")
        raise
