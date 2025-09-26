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
from datetime import datetime
from typing import Union

import json_parser


def tag_docker_image(source_tag: str, destination_tag: str) -> None:
    logger.info(f"Creating docker image tag '{destination_tag}' from '{source_tag}'...")
    tag_command = ["docker", "tag", source_tag, destination_tag]
    subprocess.run(tag_command, check=True)


def build_docker_image(
    tag: str,
    accelerator_version: str,
    image_type: str,
    os_version: str,
    python_version: str,
    pytorch_version: str,
    onnxruntime_version: str,
    quark_version: Union[str, None],
    quark_from_source: bool,
    git_token: Union[str, None],
    git_token_from_env: Union[str, None],
    no_cache: bool,
) -> str:
    dockerfile = json_parser.get_dockerfile(os_version, accelerator_version)
    base_image = json_parser.get_dockerfile_base_image(os_version, accelerator_version, image_type)
    logger.info(f"Building docker image '{tag}'...")
    if quark_version is not None:
        from_source_str = "from source" if quark_from_source else "from pip install"
        logger.info(f"Quark version: {quark_version} {from_source_str}")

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
            else:
                git_token_env_name = git_token_from_env
            build_args += ["--secret", f"id=git_token,env={git_token_env_name}"]

    build_args += ["--no-cache"] if no_cache else []
    build_args += [".."]
    build_env = os.environ.copy()
    build_env["DOCKER_BUILDKIT"] = "1"
    build_env["BUILDKIT_PROGRESS"] = "plain"

    subprocess.run(["docker", "build"] + build_args, check=True, env=build_env)


def docker_login(registry: str, username: str, password: str) -> None:
    login_command = [
        "docker",
        "login",
        f"{registry}",
        "-u",
        f"{username}",
        "--password-stdin",
    ]
    logger.info(f"Logging in to registry {registry}...")
    logger.debug(f"Docker login command: {' '.join(login_command)}")
    subprocess.run(login_command, input=f"{password}\n", text=True, check=True)


def push_docker_image(image_name: str) -> None:
    logger.info(f"Pushing image {image_name}...")
    push_command = ["docker", "push", f"{image_name}"]
    subprocess.run(push_command, check=True)


def cli_parser() -> argparse.Namespace:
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
    logger.info(f"Trying to delete Docker image '{tag}'...")
    tag = tag if tag.endswith("/") else tag + "/"
    _, repository_path = docker_registry.split("/", maxsplit=1) if "/" in docker_registry else ["", docker_registry]

    # Check whether the repository_path exists in the remote
    jf_rt_s_count_command = ["jf", "rt", "s", "--count", tag]
    result = subprocess.run(jf_rt_s_count_command, check=True, capture_output=True)
    found_image = int(result.stdout) > 0

    # Only delete image when it is found
    if found_image:
        logger.info(f"Docker image '{tag}' found. Deleting it...")
        jf_rt_del_command = ["jf", "rt", "del", "--quiet", tag]
        result = subprocess.run(jf_rt_del_command, check=True, capture_output=True)
        logger.info(result.stdout)
    else:
        logger.info(f"Docker image '{tag}' not found...")


def list_remote_images(docker_registry: str, image_name: str):
    logger.info(f"Listing remote Docker images from '{docker_registry}'...")
    _, repository_path = docker_registry.split("/", maxsplit=1) if "/" in docker_registry else ["", docker_registry]

    jf_rt_s_command = ["jf", "rt", "s", f"{repository_path}/{image_name}/*/manifest.json"]
    result = subprocess.run(jf_rt_s_command, check=True, capture_output=True)
    json_parser.list_remote_images(result.stdout)


def delete_remote_image_older_than(older_than: str, docker_registry: str, pattern: str = None):
    pattern = pattern if pattern else ""
    logger.info(
        f"Trying to delete Docker images with pattern '{pattern}' older than {older_than} from {docker_registry}..."
    )
    _, repository_path = docker_registry.split("/", maxsplit=1) if "/" in docker_registry else ["", docker_registry]

    older_than_timestamp = datetime.strptime(older_than, "%Y/%m/%d").timestamp()
    jf_rt_s_command = ["jf", "rt", "s", f"{repository_path}/{pattern}*/manifest.json"]
    try:
        result = subprocess.run(jf_rt_s_command, check=True, capture_output=True)
    except subprocess.CalledProcessError as e:
        logger.warning(result.stdout.decode())
        logger.error(result.stderr.decode())
        raise

    images_json = json.loads(result.stdout)
    for image_meta in images_json:
        created_timestamp = datetime.fromisoformat(image_meta["created"]).timestamp()
        if created_timestamp < older_than_timestamp:
            delete_remote_image(docker_registry, image_meta["path"].replace("/manifest.json", ""))
        else:
            logger.info(f"Skipping deletion of {image_meta['path'].replace('/manifest.json', '')}")


def main():
    args = cli_parser()
    if args.list_supported_images:
        json_parser.list_supported_images()
    elif args.list_remote_images:
        list_remote_images(args.docker_registry, args.image_name)
    elif args.delete is not None or args.delete_older_than:
        # Login is optional, but must be done before docker build when base_image is private
        if args.docker_username and args.docker_secret:
            logger.info(f"Logging in to registry {args.docker_registry}...")
            docker_username = (
                args.docker_username if not args.docker_credentials_from_env else os.environ.get(args.docker_username)
            )
            docker_secret = (
                args.docker_secret if not args.docker_credentials_from_env else os.environ.get(args.docker_secret)
            )
            docker_login(registry=args.docker_registry, username=docker_username, password=docker_secret)
        if args.delete_older_than:
            delete_remote_image_older_than(args.delete_older_than, args.docker_registry, args.delete)
        else:
            delete_remote_image(args.docker_registry, args.delete)
    else:
        tag = f"{args.image_name}:{args.image_version}-{args.accelerator_version.replace('-', '')}-{args.image_type}-py{args.python_version}-torch{args.pytorch_version}-onnxruntime{args.onnxruntime_version}-{args.os_version.replace('-', '')}"
        latest_tag = f"{args.image_name}:latest-{args.accelerator_version.replace('-', '')}-{args.image_type}-py{args.python_version}-torch{args.pytorch_version}-onnxruntime{args.onnxruntime_version}-{args.os_version.replace('-', '')}"

        if args.save_image_name_to_file:
            with open(args.save_image_name_to_file, "w") as f:
                f.write(tag)
            logger.info(f"Image name '{tag}' saved to {args.save_image_name_to_file}.")

        # Login is optional, but must be done before docker build when base_image is private
        if args.docker_username and args.docker_secret:
            logger.info(f"Logging in to registry {args.docker_registry}...")
            docker_username = (
                args.docker_username if not args.docker_credentials_from_env else os.environ.get(args.docker_username)
            )
            docker_secret = (
                args.docker_secret if not args.docker_credentials_from_env else os.environ.get(args.docker_secret)
            )
            docker_login(registry=args.docker_registry, username=docker_username, password=docker_secret)

        if not args.skip_build:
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
                tag_docker_image(source_tag=tag, destination_tag=latest_tag)
                logger.info(f"Docker image '{latest_tag}' was tagged as latest successfully.")

        if args.push:
            logger.info(f"Pushing Docker image '{tag}'...")
            image_name = f"{args.docker_registry}/{tag}"
            tag_docker_image(source_tag=tag, destination_tag=image_name)
            push_docker_image(image_name=image_name)
            logger.info(f"Push docker image '{tag}' to {args.docker_registry} successfully.")
            if args.tag_as_latest:
                latest_image_name = f"{args.docker_registry}/{latest_tag}"
                tag_docker_image(source_tag=latest_tag, destination_tag=latest_image_name)
                push_docker_image(image_name=latest_image_name)
                logger.info(f"Push docker image '{latest_tag}' to {args.docker_registry} successfully.")


if __name__ == "__main__":
    log_level = os.environ.get("LOG_LEVEL", "DEBUG").upper()
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=log_level)

    main()
