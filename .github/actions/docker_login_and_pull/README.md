# Docker Login and Pull Action

A reusable GitHub Actions step that configures Docker login (when credentials are provided) and pulls a Docker image by calling `.github/scripts/docker_login_and_pull.py`. Handles both private registry and public image pulls.

## Overview

This action:

- Calls the shared Python script for all login/pull logic (single source of truth)
- Supports private registries (login, pull, tag) and public Docker Hub
- Is intended to be used **after** a "Select Docker image" step that provides `registry`, `image`, `tag`, `is_public`, and `full_image_tag`

## Usage

Use after a step that selects the Docker image (e.g. `select-docker-image`). Pass that step’s outputs and your registry secrets into the action:

```yaml
- name: Select Docker image
  id: select-docker-image
  run: |
    python .github/scripts/select_docker_image/select_docker_image_for_ci.py \
      --accelerator-version ${{ inputs.accelerator-version }} \
      --os-version ${{ inputs.os-version }} \
      --python-version ${{ inputs.python-version }} \
      --pytorch-version ${{ inputs.torch-version }} \
      --onnxruntime-version ${{ inputs.onnxruntime-version }} \
      --transformers-version ${{ inputs.transformers-version }}

- name: Configure Docker login (when needed) and pull image
  id: docker-pull
  uses: ./.github/actions/docker_login_and_pull
  with:
    registry: ${{ steps.select-docker-image.outputs.registry }}
    image: ${{ steps.select-docker-image.outputs.image }}
    tag: ${{ steps.select-docker-image.outputs.tag }}
    image-tag: ${{ steps.select-docker-image.outputs.image_tag }}
    is-public: ${{ steps.select-docker-image.outputs.is_public }}
    full-image-tag: ${{ steps.select-docker-image.outputs.full_image_tag }}
    registry-username: ${{ secrets.XCOARTIFACTORY_USERNAME }}
    registry-password: ${{ secrets.XCOARTIFACTORY_SECRET }}

- name: Use the image
  run: docker run --rm ${{ steps.docker-pull.outputs.image }} echo "Hello"
```

## Inputs

| Input | Required | Description |
|-------|----------|-------------|
| `registry` | Yes | Docker registry URL (e.g. `Docker registry URL (e.g., 'xcoartifactory.xilinx.com/uai-docker-local', 'registry.amd.com/dockerhub/library', 'docker.io')`). |
| `image` | Yes | Docker image name (e.g. `amd_quark`). |
| `tag` | Yes | Docker image tag (e.g. `latest-rocm7.1-base-py3.12-torch2.10.0-onnxruntime1.22.2-ubuntu22.04`). |
| `image-tag` | Yes | Normalized image tag without registry (e.g. `amd_quark:latest-rocm7.1-base-py3.12-torch2.10.0-onnxruntime1.22.2-ubuntu22.04`). |
| `is-public` | Yes | `true` or `false`. |
| `full-image-tag` | Yes | Full image tag with registry prefix (e.g.m 'xcoartifactory.xilinx.com/uai-docker-local/amd_quark:latest-rocm7.1-base-py3.12-torch2.10.0-onnxruntime1.22.2-ubuntu22.04'). |
| `registry-username` | No | Docker registry username (e.g. from secrets). Required for private images. |
| `registry-password` | No | Docker registry password/token (e.g. from secrets). Required for private images. |

## Outputs

| Output | Description |
|--------|-------------|
| `image` | Normalized Docker image name that was pulled (same as script’s `image` output). |

## Authentication

- If `registry-username`, `registry-password`, and `registry` are all set, the script logs in, pulls (and tags as needed) for private or non–Docker-Hub public registries.
- For public images on `docker.io`, login is skipped when no credentials are needed.
- Pass credentials via workflow secrets; do not hardcode them.

## Notes

- Docker must be available on the runner.
- This action delegates to `.github/scripts/docker_login_and_pull.py`; see that script for full behavior (e.g. normalization, tagging).
- For security, pass `registry-password` (and other secrets) from workflow secrets only.
