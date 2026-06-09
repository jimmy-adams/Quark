#!/usr/bin/env python3
#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Handle Docker login and pull operations for CI/CD workflows.

This script handles Docker registry authentication and image pulling
based on whether the image is public or private.
"""
# TODO: Unify with tools/ci/docker/manage_docker_image.py which handles similar
# Docker operations (login, tag, push, delete). Consider consolidating shared
# functionality to reduce code duplication.

import argparse
import os
import subprocess
import sys


def docker_login(registry: str, username: str, password: str) -> bool:
    """Authenticate with a Docker registry.

    Performs docker login using the provided credentials. The password
    is passed via stdin to avoid exposing it in process lists.

    Args:
        registry: Docker registry URL (e.g., 'docker.io', 'xcoartifactory.xilinx.com/uai-docker-local')
        username: Registry username
        password: Registry password (will be passed via stdin)

    Returns:
        True if login successful, False otherwise

    Note:
        Errors are printed to stderr but exceptions are caught and
        converted to False return value.
    """
    try:
        process = subprocess.Popen(
            ["docker", "login", registry, "-u", username, "--password-stdin"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        stdout, stderr = process.communicate(input=password)
        if process.returncode != 0:
            print(f"Error logging in to {registry}: {stderr}", file=sys.stderr)
            return False
        return True
    except Exception as e:
        print(f"Error during docker login: {e}", file=sys.stderr)
        return False


def docker_pull(image_tag: str) -> bool:
    """Pull a Docker image from a registry.

    Executes 'docker pull' command for the specified image tag.

    Args:
        image_tag: Full image tag including registry if needed
            (e.g., 'rocm/pytorch:tag' or 'registry.com/image:tag')

    Returns:
        True if pull successful, False otherwise

    Note:
        Errors are printed to stderr but exceptions are caught and
        converted to False return value.
    """
    try:
        subprocess.run(
            ["docker", "pull", image_tag],
            capture_output=True,
            text=True,
            check=True,
        )
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error pulling image {image_tag}: {e.stderr}", file=sys.stderr)
        return False


def docker_tag(source_tag: str, target_tag: str) -> bool:
    """Create a new tag for an existing Docker image.

    Executes 'docker tag' command to create an alias for an image.
    This is useful for normalizing image names after pulling from
    registries with different naming conventions.

    Args:
        source_tag: Existing image tag to copy from
        target_tag: New tag name to create

    Returns:
        True if tagging successful, False otherwise

    Note:
        Errors are printed to stderr but exceptions are caught and
        converted to False return value.
    """
    try:
        subprocess.run(
            ["docker", "tag", source_tag, target_tag],
            capture_output=True,
            text=True,
            check=True,
        )
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error tagging image: {e.stderr}", file=sys.stderr)
        return False


def main():
    """Main entry point for Docker login and pull operations.

    Handles Docker registry authentication and image pulling based on
    whether the image is public or private. Supports three scenarios:
    1. Private images: Requires login, pulls with full registry path
    2. Public images from non-default registries: Optional login, pulls with registry
    3. Public images from docker.io: No login needed, pulls directly

    The script normalizes image tags for internal registry compatibility
    and writes the final image name to GITHUB_OUTPUT for use in workflows.

    Raises:
        SystemExit: If any Docker operation fails, the script exits with
            a non-zero status code.
    """
    parser = argparse.ArgumentParser(description="Handle Docker login and pull operations for CI/CD")
    parser.add_argument(
        "--registry",
        required=True,
        help="Docker registry URL (e.g., 'xcoartifactory.xilinx.com/uai-docker-local', 'registry.amd.com/dockerhub/library', 'docker.io')",
    )
    parser.add_argument(
        "--image",
        required=True,
        help="Docker image name",
    )
    parser.add_argument(
        "--tag",
        required=True,
        help="Docker image tag",
    )
    parser.add_argument(
        "--image-tag",
        required=True,
        help="Docker image tag without registry prefix",
    )
    parser.add_argument(
        "--is-public",
        required=True,
        choices=["true", "false"],
        help="Whether the image is public",
    )
    parser.add_argument(
        "--full-image-tag",
        required=True,
        help="Full image tag with registry prefix (e.g.m 'xcoartifactory.xilinx.com/uai-docker-local/amd_quark:latest-rocm7.1-base-py3.12-torch2.10.0-onnxruntime1.22.2-ubuntu22.04')",
    )
    parser.add_argument(
        "--registry-username",
        default=None,
        help="Docker registry username (from secrets)",
    )
    parser.add_argument(
        "--registry-password",
        default=None,
        help="Docker registry password (from secrets)",
    )

    args = parser.parse_args()

    # Parse boolean flag from string ("true" or "false")
    is_public = args.is_public == "true"

    # Determine if we have valid credentials for registry authentication
    # Note: Empty strings from GitHub secrets are treated as None/empty
    # All three credential components must be present and non-empty
    has_credentials = args.registry_username and args.registry_password and args.registry

    # Handle three scenarios based on image type and registry
    if not is_public:
        if has_credentials:
            # Scenario 1: Private image - requires authentication
            # Private images always need login before pull
            print(f"Logging in to private registry: {args.registry}")
            if not docker_login(args.registry, args.registry_username, args.registry_password):
                sys.exit(1)
            print(f"Pulling private image: {args.full_image_tag}")
            if not docker_pull(args.full_image_tag):
                sys.exit(1)
            # Tag without registry prefix for use in docker run commands
            print(f"Tagging image: {args.image_tag}")
            if not docker_tag(args.full_image_tag, args.image_tag):
                sys.exit(1)
            final_image = args.image_tag
        else:
            sys.exit(1)
    elif is_public and args.registry != "docker.io":
        # Scenario 2: Public image from non-default registry
        # Some registries require authentication even for public images(for example, registry.amd.com/dockerhub/library/ubuntu:22.04)
        # If credentials are provided, attempt login
        if has_credentials:
            print(f"Logging in to registry: {args.registry}")
            if not docker_login(args.registry, args.registry_username, args.registry_password):
                sys.exit(1)
        print(f"Pulling public image from non-default registry: {args.full_image_tag}")
        if not docker_pull(args.full_image_tag):
            sys.exit(1)
        # Tag without registry prefix for use in docker run commands
        print(f"Tagging image: {args.image_tag}")
        if not docker_tag(args.full_image_tag, args.image_tag):
            sys.exit(1)
        final_image = args.image_tag
    else:
        # Scenario 3: Public image from docker.io (default registry)
        # No authentication required - pull directly using normalized tag
        print(f"Pulling public image from docker.io: {args.image_tag}")
        if not docker_pull(args.image_tag):
            sys.exit(1)
        final_image = args.image_tag

    # Write the final image name to GITHUB_OUTPUT for use in subsequent workflow steps
    # This allows workflows to reference the image using: ${{ steps.docker-pull.outputs.image }}
    # GITHUB_OUTPUT is set by GitHub Actions and points to a file where step outputs are written
    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        try:
            # Append output in format: key=value
            with open(github_output, "a") as f:
                f.write(f"image={final_image}\n")
        except OSError as e:
            # Non-fatal error - log warning but don't fail the step
            # The image was successfully pulled, just couldn't write the output
            print(f"Warning: Could not write to GITHUB_OUTPUT: {e}", file=sys.stderr)

    print(f"Successfully prepared image: {final_image}")


if __name__ == "__main__":
    main()
