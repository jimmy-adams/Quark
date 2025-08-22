#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import json
import os
import re
from typing import Dict, List, Optional

SUPPORTED_IMAGES_JSON = os.path.join(os.path.dirname(__file__), "supported_images.json")


def _load_config_json(name_only: str = False) -> dict[str, dict]:
    with open(SUPPORTED_IMAGES_JSON) as f:
        supported_images = json.load(f)
        if name_only:
            return supported_images.keys()
        return supported_images


def _list_accelerator_versions(os_name: str, os_version: str, accelerator: str) -> list[str]:
    data = _load_config_json()
    assert os_name in list(data.keys()), f"Invalid base OS ({os_name})."
    assert os_version in list(data[os_name].keys()), f"Invalid OS version ({os_version})."
    assert accelerator in ("cpu', 'rocm', 'cuda"), f"Invalid accelerator ({accelerator})."

    # All keys inside {"os_name" : {"os_version" : "accelerator": { }}}
    accelerator_meta = set(data[os_name][os_version][accelerator].keys())
    # os_name.os_version.accelerator only has 3 types of keys: dockerfile, description and accelerator_version
    accelerator_meta.remove("dockerfile")
    accelerator_meta.remove("description")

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
            continue
        if re.fullmatch(numeric_dot_version_regex, version):
            continue
        else:
            raise ValueError(
                f"Invalid accelerator version ({version}). "
                "It must be an empty string or consist only of numerical digits and dots (e.g., '', '6.2', '6.3.4')."
            )
    assert len(accelerator_meta) >= 1, "invalid accelerator metadata. There must be at least one accelerator version."
    return list(accelerator_meta)


def _split_name_from_version(name_with_version: str, empty_version_as_none: bool | None = False) -> list[str]:
    meta = name_with_version.split("-")
    if len(meta) == 1:
        name, version = name_with_version, None if empty_version_as_none else ""
    else:
        name, version = meta[0], meta[1]
    return name, version


def get_dockerfile(os_version: str, accelerator: str) -> str:
    """Returns the Dockerfile for the specified OS and accelerator pair

    Args:
        os_version: OS with version following the format name-version. E.g., `ubuntu-22.04`
        accelerator: Accelerator with version following the format name[-version]. E.g., `cpu` or `rocm-6.2.4`
    Returns:
        Dockerfile path for the specified OS and accelerator pair
    """

    data = _load_config_json()
    accelerator_name, _ = _split_name_from_version(accelerator)
    os_name, os_version = _split_name_from_version(os_version)

    assert os_name in list(data.keys()), f"Invalid base OS ({os_name})."
    assert os_version in list(data[os_name].keys()), f"Invalid OS version ({os_version})."
    assert accelerator_name in list(data[os_name][os_version].keys()), f"Invalid accelerator ({accelerator_name})."
    return os.path.join(os.path.dirname(__file__), data[os_name][os_version][accelerator_name]["dockerfile"])


def get_dockerfile_base_image(os_version: str, accelerator: str, image_type: str) -> str:
    """Returns the Docker base image for the specified OS, accelerator and image_type triple.

    Args:
        os_version: OS with version following the format name-version. E.g., `ubuntu-22.04`
        accelerator: Accelerator with version following the format name[-version]. E.g., `cpu` or `rocm-6.2.4`
        image_type: Image type. One of `base`, `runtime` or `devel`.
    Returns:
        Dockerfile path for the specified OS and accelerator pair
    """
    data = _load_config_json()
    accelerator_name, accelerator_version = _split_name_from_version(accelerator)
    os_name, os_version = _split_name_from_version(os_version)

    assert os_name in list(data.keys()), f"Invalid base OS ({os_name})."
    assert os_version in list(data[os_name].keys()), f"Invalid OS version ({os_version})."
    assert accelerator_name in list(data[os_name][os_version].keys()), f"Invalid accelerator ({accelerator_name})."
    assert accelerator_version in list(data[os_name][os_version][accelerator_name].keys()), (
        f"Invalid accelerator version ({accelerator_version})."
    )
    assert image_type in ("base', 'runtime', 'devel"), f"Invalid image_type ({image_type})."
    all_images = list(data[os_name][os_version][accelerator_name][accelerator_version].keys())
    for image in all_images:
        if image_type in set(data[os_name][os_version][accelerator_name][accelerator_version][image]["image_type"]):
            return image
    raise RuntimeError("No base image found for the specified (os_version, accelerator, image_type) triple.")


def list_supported_accelerator_versions(os_version: str) -> list[str]:
    """List supported accelerator versions to build docker images for Quark compatible with the specified OS version.

    Args:
        os_version: OS version to filter the accelerators. E.g., `ubuntu-22.04`
    Returns:
        List of supported accelerator versions for the specified OS version.
    """

    data = _load_config_json()
    os_name, os_version = _split_name_from_version(os_version, empty_version_as_none=True)
    assert os_name in list(data.keys()), f"Invalid OS version ({os_version})."
    assert os_version in list(data[os_name].keys()), f"Invalid OS version ({os_version})."

    accelerator_names = list(data[os_name][os_version].keys())
    supported_accelerator_version = []
    for name in accelerator_names:
        keys = _list_accelerator_versions(os_name, os_version, name)
        for key in keys:
            if len(key) > 0:
                supported_accelerator_version.append(f"{name}-{key}")
            else:
                supported_accelerator_version.append(name)
    return supported_accelerator_version


def list_supported_image_type(os_version: str, accelerator_version: str) -> list[str]:
    """List supported image types for the specified OS and Accelerator.

    Args:
        os_version: OS version to filter the image types. E.g., `ubuntu-22.04`
        accelerator_version: Accelerator version to filter the image types. E.g., `rocm-6.3.4`
    Returns:
        List of supported image types for the specified arguments
    """

    data = _load_config_json()
    os_name, os_version = _split_name_from_version(os_version)
    accelerator_name, accelerator_version_only = _split_name_from_version(accelerator_version)
    assert os_name in list(data.keys()), f"Invalid OS name ({os_name})."
    assert os_version in list(data[os_name].keys()), f"Invalid OS version ({os_version})."
    assert accelerator_name in list(data[os_name][os_version].keys()), f"Invalid Accelerator name ({accelerator_name})."
    supported_accelerator_version = _list_accelerator_versions(os_name, os_version, accelerator_name)
    assert accelerator_version_only in supported_accelerator_version, (
        f"Invalid Accelerator version ({accelerator_version_only})."
    )
    image_types = set()
    for _, base_image_meta in data[os_name][os_version][accelerator_name][accelerator_version_only].items():
        for name in base_image_meta["image_type"]:
            image_types.add(name)
    return list(image_types)


def list_supported_os() -> list[str]:
    """List all supported Operating Systems

    Note that this function does not take into account the accelerator version.
    """

    data = _load_config_json()
    supported = []
    for os_name, os_version_meta in data.items():
        for os_version in os_version_meta.keys():
            supported.append(f"{os_name}-{os_version}")
    return supported


def _list_supported_base_image_properties(
    os_version: str, accelerator_version: str, image_type: str, property_name: str
) -> list[str]:
    data = _load_config_json()
    supported_os = list_supported_os()
    assert os_version in supported_os, f"Invalid OS {os_version}. Supported OSes are {supported_os}."

    supported_accelerator_versions = list_supported_accelerator_versions(os_version)
    assert accelerator_version in supported_accelerator_versions, (
        f"Invalid accelerator version {accelerator_version}. Supported versions are {supported_accelerator_versions}"
    )
    supported_image_types = list_supported_image_type(os_version, accelerator_version)
    assert image_type in supported_image_types, (
        f"Invalid image_type {image_type}. Supported image_types are {supported_image_types}"
    )

    os_name, os_version = _split_name_from_version(os_version)
    accelerator_name, accelerator_version = _split_name_from_version(accelerator_version)
    all_base_image_meta = data[os_name][os_version][accelerator_name][accelerator_version].values()
    for base_image_meta in all_base_image_meta:
        if image_type in base_image_meta["image_type"]:
            return list(base_image_meta[property_name])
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
                    Python: 3.9, 3.10, 3.11, 3.12
                    PyTorch: 2.5.1, 2.6.0
                    ONNX Runtime: 1.20.1, 1.21.1, 1.22.0


            Accelerator: rocm 6.2.4
                Image: rocm/dev-ubuntu-22.04:6.2.4-complete
                    Image type: devel
                    Python: 3.10, 3.11, 3.12
                    PyTorch: 2.6.0
                    ONNX Runtime: 1.20.1, 1.21.1, 1.22.0
                Image: rocm/dev-ubuntu-22.04:6.2.4
                    Image type: base, runtime
                    Python: 3.10, 3.11, 3.12
                    PyTorch: 2.6.0
                    ONNX Runtime: 1.20.1, 1.21.1, 1.22.0
    ```
    """
    data = _load_config_json()
    for os_name, os_version_meta in data.items():
        for os_version in os_version_meta.keys():
            print(f"{os_name}-{os_version}:")
            for accelerator_name in os_version_meta[os_version].keys():
                accelerator_versions = _list_accelerator_versions(os_name, os_version, accelerator_name)
                for accelerator_version in accelerator_versions:
                    print(f"   Accelerator: {accelerator_name} {accelerator_version}")
                    for base_image in data[os_name][os_version][accelerator_name][accelerator_version].keys():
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

    images_json = json.loads(input_json)
    print("Remote images found in the registry:")
    for image_meta in images_json:
        print(f"\t{image_meta['path'].replace('/manifest.json', '')}")
