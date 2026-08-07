#!/usr/bin/env python3
#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Builds and publish Docker images for Quark.

Based on the provided base image, Python version, and other parameters.

Reference: https://gitenterprise.xilinx.com/AMDNeuralOpt/devops/tree/main/docker_builder
"""

import argparse
import json
import logging
import os
import subprocess
import time
from datetime import datetime

import json_parser

# Retry defaults for `docker build`. The base image (`FROM ...`) is pulled from a
# public registry, so transient failures such as Docker Hub / registry rate
# limiting (HTTP 429) or network blips can make an otherwise-valid build fail.
# Retrying with exponential backoff makes the CI matrix resilient to those.
DOCKER_BUILD_MAX_ATTEMPTS = int(os.environ.get("DOCKER_BUILD_MAX_ATTEMPTS", "4"))
DOCKER_BUILD_RETRY_BACKOFF_SECONDS = int(os.environ.get("DOCKER_BUILD_RETRY_BACKOFF_SECONDS", "30"))

# Retry defaults for `docker login`. The registry's TLS handshake can time out
# transiently (e.g. "Client.Timeout exceeded while awaiting headers"), which
# fails an otherwise-valid login. Retrying with exponential backoff makes the
# CI matrix resilient to those blips.
DOCKER_LOGIN_MAX_ATTEMPTS = int(os.environ.get("DOCKER_LOGIN_MAX_ATTEMPTS", "4"))
DOCKER_LOGIN_RETRY_BACKOFF_SECONDS = int(os.environ.get("DOCKER_LOGIN_RETRY_BACKOFF_SECONDS", "30"))


def _run_docker_build_with_retries(
    docker_build_command: list[str],
    build_env: dict[str, str],
    max_attempts: int = DOCKER_BUILD_MAX_ATTEMPTS,
    backoff_seconds: int = DOCKER_BUILD_RETRY_BACKOFF_SECONDS,
) -> None:
    """Run ``docker build`` with exponential-backoff retries.

    ``docker build`` can fail transiently when the base image cannot be resolved
    or pulled (e.g. registry rate limiting with HTTP 429, or a network blip). Such
    failures surface as a non-zero exit code. Retrying with exponential backoff
    lets the large CI build matrix recover instead of failing the whole run.

    Args:
        docker_build_command: The full ``docker build ...`` command to execute.
        build_env: Environment variables to pass to the subprocess.
        max_attempts: Total number of attempts before giving up (>= 1).
        backoff_seconds: Base backoff in seconds; attempt N waits
            ``backoff_seconds * 2**(N-1)`` before retrying.

    Raises:
        subprocess.CalledProcessError: If every attempt fails.
    """
    max_attempts = max(1, max_attempts)
    for attempt in range(1, max_attempts + 1):
        try:
            subprocess.run(docker_build_command, check=True, env=build_env)
            return
        except subprocess.CalledProcessError:
            if attempt >= max_attempts:
                logger.error(f"Docker build failed after {attempt} attempt(s); giving up.")
                raise
            wait_seconds = backoff_seconds * (2 ** (attempt - 1))
            logger.warning(
                f"Docker build attempt {attempt}/{max_attempts} failed "
                f"(possibly a transient base-image pull / rate-limit error). "
                f"Retrying in {wait_seconds}s..."
            )
            time.sleep(wait_seconds)


def tag_docker_image(source_tag: str, destination_tag: str) -> None:
    """Tag a Docker image with a new tag name.

    Args:
        source_tag: The existing Docker image tag to copy from.
        destination_tag: The new tag name to apply to the image.

    Raises:
        subprocess.CalledProcessError: If the docker tag command fails.
    """
    logger.info(f"Tagging docker image: '{source_tag}' -> '{destination_tag}'")
    tag_command = ["docker", "tag", source_tag, destination_tag]
    logger.debug(f"Executing command: {' '.join(tag_command)}")
    subprocess.run(tag_command, check=True)
    logger.debug(f"Successfully tagged image '{destination_tag}'")


def build_docker_image(
    tag: str,
    accelerator_version: str,
    image_type: str,
    os_version: str,
    python_version: str,
    pytorch_version: str,
    onnxruntime_version: str,
    quark_version: str | None,
    quark_from_source: bool,
    git_token: str | None,
    git_token_from_env: str | None,
    no_cache: bool,
) -> str:
    """Build a Docker image for Quark with specified configuration.

    This function builds a Docker image using the appropriate Dockerfile template
    based on the OS and accelerator type. It configures build arguments for
    Python, PyTorch, ONNX Runtime versions, and optionally includes Quark
    installation from source or pip.

    Args:
        tag: The Docker image tag to assign to the built image.
        accelerator_version: Accelerator type and version (e.g., 'cpu', 'rocm-6.2.4', 'cuda-11.8.0').
        image_type: Type of image to build ('base', 'devel', or 'runtime').
        os_version: Operating system version (e.g., 'ubuntu-22.04').
        python_version: Python version to install (e.g., '3.11').
        pytorch_version: PyTorch version to install (e.g., '2.6.0').
        onnxruntime_version: ONNX Runtime version to install (e.g., '1.22.0').
        quark_version: Quark version to install (git tag, branch, or commit hash).
                       Required if image_type is not 'base'.
        quark_from_source: If True, install Quark from source; otherwise use pip.
        git_token: Git token for accessing private repositories when installing from source.
        git_token_from_env: Environment variable name containing the git token.
        no_cache: If True, build without using Docker layer cache.

    Returns:
        The tag name of the built image (same as input tag parameter).

    Raises:
        subprocess.CalledProcessError: If the docker build command fails.
        FileNotFoundError: If the Dockerfile template is not found.
    """
    logger.debug("Starting docker image build with parameters:")
    logger.debug(f"  tag: {tag}")
    logger.debug(f"  accelerator_version: {accelerator_version}")
    logger.debug(f"  image_type: {image_type}")
    logger.debug(f"  os_version: {os_version}")
    logger.debug(f"  python_version: {python_version}")
    logger.debug(f"  pytorch_version: {pytorch_version}")
    logger.debug(f"  onnxruntime_version: {onnxruntime_version}")
    logger.debug(f"  quark_version: {quark_version}")
    logger.debug(f"  quark_from_source: {quark_from_source}")
    logger.debug(f"  no_cache: {no_cache}")

    dockerfile = json_parser.get_dockerfile(os_version, accelerator_version)
    base_image = json_parser.get_dockerfile_base_image(os_version, accelerator_version, image_type)
    logger.info(f"Using dockerfile: {dockerfile} and base image: {base_image}")

    logger.info(f"Building docker image '{tag}'...")
    if quark_version is not None:
        from_source_str = "from source" if quark_from_source else "from pip install"
        logger.info(f"Quark version: {quark_version} ({from_source_str})")

    build_args = [
        "--build-arg",
        f"PYTHON_VERSION={python_version}",
        "--build-arg",
        f"PYTORCH_VERSION={pytorch_version}",
        "--build-arg",
        f"ONNXRUNTIME_VERSION={onnxruntime_version}",
        "--build-arg",
        f"ACCELERATOR_VERSION={accelerator_version}",
        "--build-arg",
        f"INCLUDE_QUARK_VERSION={quark_version if image_type.lower() != 'base' and quark_version is not None else ''}",
        "--build-arg",
        f"IMAGE_TYPE={image_type}",
        "--build-arg",
        f"IS_QUARK_FROM_SOURCE={str(quark_from_source).lower()}",
        "--build-arg",
        f"BASE_IMAGE={base_image}",
        "-t",
        tag,
        "-f",
        dockerfile,
    ]

    # https://docs.docker.com/reference/cli/docker/buildx/build/#secret
    if image_type.lower() != "base" and quark_version:
        if git_token or git_token_from_env:
            if git_token:
                git_token_env_name = "GIT_TOKEN"
                os.environ[git_token_env_name] = git_token
                logger.debug("Using git token from --git-token argument")
            else:
                git_token_env_name = git_token_from_env
                logger.debug(f"Using git token from environment variable: {git_token_from_env}")
            build_args += ["--secret", f"id=git_token,env={git_token_env_name}"]

    if no_cache:
        logger.debug("Building with --no-cache flag (cache disabled)")
        build_args += ["--no-cache"]
    else:
        logger.debug("Building with cache enabled")

    build_args += [".."]
    build_env = os.environ.copy()
    build_env["DOCKER_BUILDKIT"] = "1"
    build_env["BUILDKIT_PROGRESS"] = "plain"

    docker_build_command = ["docker", "build"] + build_args
    logger.debug(f"Executing docker build command with {len(build_args)} arguments: {' '.join(docker_build_command)}")
    _run_docker_build_with_retries(docker_build_command, build_env)
    logger.debug(f"Docker build completed successfully for '{tag}'")


def docker_login(
    registry: str,
    username: str,
    password: str,
    max_attempts: int = DOCKER_LOGIN_MAX_ATTEMPTS,
    backoff_seconds: int = DOCKER_LOGIN_RETRY_BACKOFF_SECONDS,
) -> None:
    """Authenticate with a Docker registry, retrying on transient failures with exponential backoff.

    Args:
        registry: Docker registry URL (e.g., 'xcoartifactory.xilinx.com/uai-docker-local').
        username: Username for registry authentication.
        password: Password or token for registry authentication.
        max_attempts: Total number of attempts before giving up (>= 1).
        backoff_seconds: Base backoff in seconds; attempt N waits
            ``backoff_seconds * 2**(N-1)`` before retrying.

    Raises:
        subprocess.CalledProcessError: If every attempt fails.
    """
    logger.debug(f"Preparing docker login to registry: {registry}")
    logger.debug(f"Using username: {username}")
    login_command = [
        "docker",
        "login",
        f"{registry}",
        "-u",
        f"{username}",
        "--password-stdin",
    ]
    logger.debug(f"Docker login command: {' '.join(login_command)}")

    max_attempts = max(1, max_attempts)
    for attempt in range(1, max_attempts + 1):
        logger.info(f"Logging in to registry {registry}...")
        try:
            subprocess.run(login_command, input=f"{password}\n", text=True, check=True)
            logger.debug(f"Successfully logged in to registry {registry}")
            return
        except subprocess.CalledProcessError:
            if attempt >= max_attempts:
                logger.error(f"Docker login to {registry} failed after {attempt} attempt(s); giving up.")
                raise
            wait_seconds = backoff_seconds * (2 ** (attempt - 1))
            logger.warning(
                f"Docker login attempt {attempt}/{max_attempts} failed "
                f"(possibly a transient registry timeout). Retrying in {wait_seconds}s..."
            )
            time.sleep(wait_seconds)


def push_docker_image(image_name: str) -> None:
    """Push a Docker image to a registry.

    Args:
        image_name: Full image name including registry (e.g.,
                   'xcoartifactory.xilinx.com/uai-docker-local/amd_quark:tag').

    Raises:
        subprocess.CalledProcessError: If the docker push command fails.
    """
    logger.info(f"Preparing to push image {image_name}...")
    push_command = ["docker", "push", f"{image_name}"]
    logger.debug(f"Executing command: {' '.join(push_command)}")
    subprocess.run(push_command, check=True)
    logger.debug(f"Successfully pushed image '{image_name}'")


def cli_parser() -> argparse.Namespace:
    """Parse command-line arguments and validate them.

    This function sets up the argument parser with all available options for
    building, pushing, listing, and deleting Docker images. It also performs
    validation to ensure required arguments are provided and combinations are valid.

    Returns:
        Parsed and validated command-line arguments.

    Raises:
        AssertionError: If required arguments are missing or invalid combinations
                       are provided.
    """
    parser = argparse.ArgumentParser(description="Build Docker images for Quark.")
    parser.add_argument(
        "--list-supported-images",
        action="store_true",
        help="List supported images.",
    )
    parser.add_argument(
        "--list-remote-images",
        action="store_true",
        help="List existing docker images on --docker-registry.",
    )
    parser.add_argument(
        "--os-version",
        help="Operating system for the image with its version (e.g., ubuntu-22.04). See options through --list-supported-images.",
    )
    parser.add_argument(
        "--accelerator-version",
        help="The accelerator with the specified runtime version following the format <accelerator>[-<version>]. "
        "(e.g. cpu, rocm-6.2.4, cuda-11.8.0). The cpu accelerator does not require version. See options through --list-supported-images.",
    )
    parser.add_argument(
        "--image-type",
        choices=["base", "devel", "runtime"],
        help="Image type for the image (e.g., devel). "
        "One of base, devel, runtime. "
        "devel images include quark and extra packages for development and testing. "
        "runtime images do not include extra packages. "
        "base does not include quark nor extra packages.",
    )
    parser.add_argument(
        "--python-version",
        help="Python version. Each --image-os --accelerator --image-type may have different Python support. See options through --list-supported-images.",
    )
    parser.add_argument(
        "--pytorch-version",
        help="Pytorch version. Each --image-os --accelerator --image-type may have different PyTorch support. See options through --list-supported-images.",
    )
    parser.add_argument(
        "--onnxruntime-version",
        help="ONNX Runtime version. Each --image-os --accelerator --image-type may have different ONNX Runtime support. See options through --list-supported-images.",
    )
    parser.add_argument(
        "--quark-version",
        help="Quark version to install when --image-type is not `base`. Git tag, branch or commit hash or Artifactory path are accepted (e.g. v0.8.1, main, release/0.8, 77342e1340).",
    )
    parser.add_argument(
        "--quark-from-source",
        action="store_true",
        help="Install Quark from source instead of pip install from the artifactory server when --image-type is not `base`.",
    )
    parser.add_argument(
        "--git-token",
        default=None,
        help="Git token to use when --quark-version is specified. Either --git-token or --git-token-from-env must be specified.",
    )
    parser.add_argument(
        "--git-token-from-env",
        default=None,
        help="Environment variable name to read the git token from when --quark-version is specified. Either --git-token or --git-token-from-env must be specified.",
    )
    parser.add_argument(
        "--image-name",
        default="amd_quark",
        help="Image name for the docker image (e.g., amd_quark). Default is amd_quark",
    )
    parser.add_argument(
        "--image-version",
        help="Version name for the new Docker image. It can be a Quark official release (e.g., 0.8.1) or a nightly release (e.g., devYYYYMMDD).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Build the docker image from scratch instead of reusing docker layer cache.",
    )
    parser.add_argument(
        "--docker-registry",
        default="xcoartifactory.xilinx.com/uai-docker-local",
        help="Registry to store the image at. Default is xcoartifactory.xilinx.com/uai-docker-local",
    )
    parser.add_argument(
        "--docker-username",
        default=None,
        help="Optional: Username with permission to push the specified --tag to the --docker-registry",
    )
    parser.add_argument(
        "--docker-credentials-from-env",
        action="store_true",
        help="Read the docker credentials (aka --docker-username and --docker-secret) from environment variables.",
    )
    parser.add_argument(
        "--docker-secret",
        default=None,
        help="Optional: Username's secret/PAT to push the specified --tag to the --docker-registry",
    )
    parser.add_argument("--push", action="store_true", help="Optional: Push the image to the registry.")
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Optional: Skip the docker build step. Must be used with --push --docker-username <username> --docker-secret <secret> or --save-image-name-to-file.",
    )
    parser.add_argument(
        "--save-image-name-to-file",
        default=None,
        help="Optional: Save the image name to the specified file. Useful to pass the image name to another script.",
    )
    parser.add_argument(
        "--delete",
        default=None,
        help="Optional: Delete the specified image from the registry. Can be used with --delete-dolder-than to specify a date range for deletion in addition to the name pattern.",
    )
    parser.add_argument(
        "--delete-older-than",
        default=None,
        help="Optional: Delete the all images from the registry older than the specified date using format YYYY/MM/DD. Can be used with --delete to specify a name pattern for deletion in addition to the date.",
    )
    parser.add_argument(
        "--tag-as-latest",
        action="store_true",
        help="Optional. When specified, the docker image will be tagged as latest by replacing --image-version with latest.",
    )

    args = parser.parse_args()
    if args.delete:
        assert args.docker_registry and args.docker_username and args.docker_secret, (
            "When --delete is specified, --docker-registry --docker-username and --docker-secret must be specified."
        )
    elif args.delete_older_than:
        assert args.docker_registry and args.docker_username and args.docker_secret, (
            "When --delete-older-than is specified, --docker-registry --docker-username and --docker-secret must be specified."
        )
        # assert args.delete, "When --delete-older-than is specified, --delete must be specified."
    elif args.list_remote_images:
        assert args.docker_registry and args.docker_username and args.docker_secret, (
            "When --list-remote-images is specified, --docker-registry, --docker-username and --docker-secret must be specified."
        )
    elif not args.list_supported_images:
        assert args.os_version is not None, "Please specify --os-version."
        supported_os = json_parser.list_supported_os()
        assert args.os_version in supported_os, f"Unsupported OS '{args.os_version}'. Select one of {supported_os}."
        supported_accelerators = json_parser.list_supported_accelerator_versions(args.os_version)
        assert args.accelerator_version is not None, "Please specify --accelerator-version."
        assert args.accelerator_version in set(supported_accelerators), (
            f"Unsupported accelerator '{args.accelerator_version}'. Select one of {supported_accelerators} for the specified --os-version."
        )

        assert args.image_type is not None, "Please specify --image-type."
        supported_image_type = json_parser.list_supported_image_type(args.os_version, args.accelerator_version)
        assert args.image_type in supported_image_type, (
            f"Unsupported --image-type. Select one of {supported_image_type}."
        )
        assert args.image_type == "base" or args.quark_version is not None or args.skip_build, (
            "Please specify --quark-version when --image-type is not base."
        )
        assert args.image_type == "base" or args.quark_from_source is not None, (
            "Please specify --quark-from-source when --image-type is not base."
        )
        assert (
            (args.quark_version is None or args.skip_build)
            or args.git_token is not None
            or args.git_token_from_env is not None
        ), "Please specify one of --git-token or --git-token-from-env when --quark-version is specified."
        assert args.python_version is not None, "Please specify --python-version."
        supported_python = json_parser.list_supported_python(args.os_version, args.accelerator_version, args.image_type)
        assert args.python_version in supported_python, (
            f"Unsupported --python-version '{args.python_version}' for --os-version '{args.os_version}' --accelerator-version '{args.accelerator_version}' --image_type '{args.image_type}'. Select one of {supported_python}."
        )
        assert args.pytorch_version is not None, "Please specify --pytorch-version."
        supported_pytorch = json_parser.list_supported_pytorch(
            args.os_version, args.accelerator_version, args.image_type
        )
        assert args.pytorch_version in supported_pytorch, (
            f"Unsupported --pytorch-version '{args.pytorch_version}' for --os-version '{args.os_version}' --accelerator-version '{args.accelerator_version}' --image-type '{args.image_type}'. Select one of {supported_pytorch}."
        )
        assert args.onnxruntime_version is not None, "Please specify --onnxruntime-version."
        supported_onnxruntime = json_parser.list_supported_onnxruntime(
            args.os_version, args.accelerator_version, args.image_type
        )
        assert args.onnxruntime_version in supported_onnxruntime, (
            f"Unsupported --onnxruntime-version '{args.onnxruntime_version}' for --os-version '{args.os_version}' --accelerator-version '{args.accelerator_version}' --image-type '{args.image_type}'. Select one of {supported_onnxruntime}."
        )
        assert args.image_version is not None, "Please specify --image-version."
        assert args.image_type != "devel" or args.quark_from_source, (
            "When --image-type devel, --quark-from-source must be specified."
        )
        assert not args.skip_build or (args.docker_registry and args.docker_username and args.docker_secret), (
            "When --skip-build is specified, --docker-registry, --docker-username and --docker-secret must be specified."
        )
        assert not args.push or args.docker_registry, "When --push is specified, --docker-registry must be specified."
    return args


def delete_remote_image(docker_registry: str, tag: str):
    """Delete a Docker image from a remote registry.

    Uses JFrog CLI (jf) to search for and delete the specified image from the
    registry. The image is only deleted if it exists in the registry.

    Args:
        docker_registry: Docker registry URL (e.g., 'xcoartifactory.xilinx.com/uai-docker-local').
        tag: Image tag or path to delete (e.g., 'amd_quark/20250523-cpu-base-py3.11-torch2.6.0-ubuntu22.04').

    Raises:
        subprocess.CalledProcessError: If the jf CLI commands fail.
    """
    logger.info(f"Trying to delete Docker image '{tag}' from registry: {docker_registry}...")
    tag = tag if tag.endswith("/") else tag + "/"
    _, repository_path = docker_registry.split("/", maxsplit=1) if "/" in docker_registry else ["", docker_registry]
    logger.debug(f"Repository path: {repository_path}")

    # Check whether the repository_path exists in the remote
    jf_rt_s_count_command = ["jf", "rt", "s", "--count", tag]
    logger.debug(f"Checking if image exists: {' '.join(jf_rt_s_count_command)}")
    result = subprocess.run(jf_rt_s_count_command, check=True, capture_output=True)
    found_image = int(result.stdout) > 0
    logger.debug(f"Image search result: {result.stdout.decode().strip()} (found: {found_image})")

    # Only delete image when it is found
    if found_image:
        logger.info(f"Docker image '{tag}' found. Deleting it...")
        jf_rt_del_command = ["jf", "rt", "del", "--quiet", tag]
        logger.debug(f"Executing delete command: {' '.join(jf_rt_del_command)}")
        result = subprocess.run(jf_rt_del_command, check=True, capture_output=True)
        logger.debug(f"Delete command output: {result.stdout.decode().strip()}")
        logger.info(result.stdout.decode().strip() if result.stdout else "Image deleted successfully")
    else:
        logger.warning(f"Docker image '{tag}' not found in registry. Skipping deletion.")


def list_remote_images(docker_registry: str, image_name: str):
    """List Docker images available in a remote registry.

    Uses JFrog CLI (jf) to search for images matching the specified name pattern
    and displays them using the json_parser.list_remote_images function.

    Args:
        docker_registry: Docker registry URL (e.g., 'xcoartifactory.xilinx.com/uai-docker-local').
        image_name: Image name pattern to search for (e.g., 'amd_quark').

    Raises:
        subprocess.CalledProcessError: If the jf CLI command fails.
    """
    logger.info(f"Listing remote Docker images from registry: {docker_registry}")
    logger.debug(f"Image name pattern: {image_name}")
    _, repository_path = docker_registry.split("/", maxsplit=1) if "/" in docker_registry else ["", docker_registry]
    logger.debug(f"Repository path: {repository_path}")

    jf_rt_s_command = ["jf", "rt", "s", f"{repository_path}/{image_name}/*/manifest.json"]
    logger.debug(f"Executing search command: {' '.join(jf_rt_s_command)}")
    result = subprocess.run(jf_rt_s_command, check=True, capture_output=True)
    logger.debug(f"Found {len(json.loads(result.stdout))} images matching pattern")
    json_parser.list_remote_images(result.stdout)


def delete_remote_image_older_than(older_than: str, docker_registry: str, pattern: str = None):
    """Delete Docker images older than a specified date from a remote registry.

    Searches for images matching the optional pattern, filters by creation date,
    and deletes those older than the specified date. Images are processed one by one.

    Args:
        older_than: Cutoff date in format 'YYYY/MM/DD' (e.g., '2025/05/27').
        docker_registry: Docker registry URL (e.g., 'xcoartifactory.xilinx.com/uai-docker-local').
        pattern: Optional image name pattern to filter by (e.g., 'amd_quark/*cpu-base').
                 If None, all images are considered.

    Raises:
        subprocess.CalledProcessError: If the jf CLI commands fail.
        ValueError: If the date format is invalid.
    """
    pattern = pattern if pattern else ""
    logger.debug("Starting deletion of old images with parameters:")
    logger.debug(f"  pattern: '{pattern}'")
    logger.debug(f"  older_than: {older_than}")
    logger.debug(f"  registry: {docker_registry}")
    logger.info(
        f"Trying to delete Docker images with pattern '{pattern}' older than {older_than} from {docker_registry}..."
    )
    _, repository_path = docker_registry.split("/", maxsplit=1) if "/" in docker_registry else ["", docker_registry]
    logger.debug(f"Repository path: {repository_path}")

    # Parse cutoff date as a date object (not datetime) to compare only dates, not times
    older_than_date = datetime.strptime(older_than, "%Y/%m/%d").date()
    logger.debug(f"Cutoff date: {older_than_date}")
    jf_rt_s_command = ["jf", "rt", "s", f"{repository_path}/{pattern}*/manifest.json"]
    logger.debug(f"Executing search command: {' '.join(jf_rt_s_command)}")
    try:
        result = subprocess.run(jf_rt_s_command, check=True, capture_output=True)
    except subprocess.CalledProcessError as e:
        logger.warning(f"Search command failed with stdout: {e.stdout.decode() if e.stdout else 'N/A'}")
        logger.error(f"Search command failed with stderr: {e.stderr.decode() if e.stderr else 'N/A'}")
        raise

    images_json = json.loads(result.stdout)
    logger.debug(f"Found {len(images_json)} images matching pattern")
    deleted_count = 0
    skipped_count = 0
    for image_meta in images_json:
        image_path = image_meta["path"].replace("/manifest.json", "")
        created_datetime = datetime.fromisoformat(image_meta["created"])
        created_date = created_datetime.date()
        logger.debug(f"Image {image_path}: created={created_date}")
        if created_date < older_than_date:
            logger.debug(f"Image {image_path} is older than cutoff, deleting...")
            delete_remote_image(docker_registry, image_path)
            deleted_count += 1
        else:
            logger.debug(
                f"Skipping deletion of {image_path} (created {created_date}, not older than {older_than_date})"
            )
            skipped_count += 1
    logger.info(f"Deletion complete: {deleted_count} deleted, {skipped_count} skipped")


def main():
    """Main entry point for the Docker image management script.

    Handles different operation modes:
    - List supported images
    - List remote images
    - Delete images (single or by date)
    - Build and optionally push images

    The function orchestrates the workflow based on command-line arguments,
    including Docker registry authentication, image building, tagging, and pushing.
    """
    logger.debug("Starting main execution")
    args = cli_parser()
    logger.debug("Parsed CLI arguments, operation mode determined")

    if args.list_supported_images:
        logger.debug("Operation: list supported images")
        json_parser.list_supported_images()
    elif args.list_remote_images:
        logger.debug("Operation: list remote images")
        logger.debug(f"Registry: {args.docker_registry}, Image name: {args.image_name}")
        list_remote_images(args.docker_registry, args.image_name)
    elif args.delete is not None or args.delete_older_than:
        logger.debug("Operation: delete images")
        logger.debug(f"Delete pattern: {args.delete}, Delete older than: {args.delete_older_than}")
        # Login is optional, but must be done before docker build when base_image is private
        if args.docker_username and args.docker_secret:
            logger.debug("Docker credentials provided, attempting login")
            docker_username = (
                args.docker_username if not args.docker_credentials_from_env else os.environ.get(args.docker_username)
            )
            docker_secret = (
                args.docker_secret if not args.docker_credentials_from_env else os.environ.get(args.docker_secret)
            )
            logger.debug(f"Using credentials from {'environment' if args.docker_credentials_from_env else 'arguments'}")
            docker_login(registry=args.docker_registry, username=docker_username, password=docker_secret)
        else:
            logger.debug("No docker credentials provided, skipping login")
        if args.delete_older_than:
            delete_remote_image_older_than(args.delete_older_than, args.docker_registry, args.delete)
        else:
            delete_remote_image(args.docker_registry, args.delete)
    else:
        logger.debug("Operation: build/push images")
        # Full-identity tag for every os family. Manylinux now bakes the
        # matrix-pinned python/torch/onnxruntime into quark-env (see
        # Dockerfile.manylinux), so it shares this tag format instead of its
        # old flat per-accelerator tag.
        tag = f"{args.image_name}:{args.image_version}-{args.accelerator_version.replace('-', '')}-{args.image_type}-py{args.python_version}-torch{args.pytorch_version}-onnxruntime{args.onnxruntime_version}-{args.os_version.replace('-', '')}"
        latest_tag = f"{args.image_name}:latest-{args.accelerator_version.replace('-', '')}-{args.image_type}-py{args.python_version}-torch{args.pytorch_version}-onnxruntime{args.onnxruntime_version}-{args.os_version.replace('-', '')}"
        logger.debug(f"Generated image tag: {tag}")
        if args.tag_as_latest:
            logger.debug(f"Generated latest tag: {latest_tag}")

        if args.save_image_name_to_file:
            logger.debug(f"Saving image name to file: {args.save_image_name_to_file}")
            with open(args.save_image_name_to_file, "w") as f:
                f.write(tag)
            logger.info(f"Image name '{tag}' saved to {args.save_image_name_to_file}.")

        # Login is optional, but must be done before docker build when base_image is private
        if args.docker_username and args.docker_secret:
            logger.debug("Docker credentials provided, attempting login")
            docker_username = (
                args.docker_username if not args.docker_credentials_from_env else os.environ.get(args.docker_username)
            )
            docker_secret = (
                args.docker_secret if not args.docker_credentials_from_env else os.environ.get(args.docker_secret)
            )
            logger.debug(f"Using credentials from {'environment' if args.docker_credentials_from_env else 'arguments'}")
            docker_login(registry=args.docker_registry, username=docker_username, password=docker_secret)
        else:
            logger.debug("No docker credentials provided, skipping login")

        if not args.skip_build:
            logger.debug("Build step enabled, proceeding with docker build")
            build_docker_image(
                tag=tag,
                accelerator_version=args.accelerator_version,
                image_type=args.image_type,
                os_version=args.os_version,
                python_version=args.python_version,
                pytorch_version=args.pytorch_version,
                onnxruntime_version=args.onnxruntime_version,
                quark_version=args.quark_version,
                quark_from_source=args.quark_from_source,
                git_token=args.git_token,
                git_token_from_env=args.git_token_from_env,
                no_cache=args.no_cache,
            )
            logger.info(f"Docker image '{tag}' was built successfully.")
            if args.tag_as_latest:
                logger.debug("Tagging image as latest")
                tag_docker_image(source_tag=tag, destination_tag=latest_tag)
                logger.info(f"Docker image '{latest_tag}' was tagged as latest successfully.")
        else:
            logger.debug("Build step skipped (--skip-build specified)")

        if args.push:
            logger.debug("Push step enabled, proceeding with docker push")
            logger.info(f"Pushing Docker image '{tag}'...")
            image_name = f"{args.docker_registry}/{tag}"
            logger.debug(f"Tagging image for registry: {tag} -> {image_name}")
            tag_docker_image(source_tag=tag, destination_tag=image_name)
            push_docker_image(image_name=image_name)
            logger.info(f"Push docker image '{tag}' to {args.docker_registry} successfully.")
            if args.tag_as_latest:
                logger.debug("Pushing latest tag")
                latest_image_name = f"{args.docker_registry}/{latest_tag}"
                logger.debug(f"Tagging latest image for registry: {latest_tag} -> {latest_image_name}")
                tag_docker_image(source_tag=latest_tag, destination_tag=latest_image_name)
                push_docker_image(image_name=latest_image_name)
                logger.info(f"Push docker image '{latest_tag}' to {args.docker_registry} successfully.")
        else:
            logger.debug("Push step skipped (--push not specified)")

    logger.debug("Main execution completed")


if __name__ == "__main__":
    log_level = os.environ.get("LOG_LEVEL", "INFO").upper()
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=log_level, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    logger.debug(f"Logging initialized with level: {log_level}")

    main()
