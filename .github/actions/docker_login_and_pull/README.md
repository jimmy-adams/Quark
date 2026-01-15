# Docker Login and Pull Action

A reusable GitHub Actions workflow step that handles Docker authentication and image pulling. It automatically detects whether private registry credentials are available and handles both private registry and public Docker Hub pulls accordingly.

## Overview

This action simplifies Docker image management in CI/CD workflows by:

- Normalizing Docker image names (removing hyphens after 'rocm' or 'ubuntu' prefixes)
- Automatically detecting and using private registry credentials when available
- Falling back to public Docker Hub pulls when credentials are not provided
- Tagging images from private registries for consistent usage

## Usage

### Basic Usage

```yaml
- name: Configure Docker login (when needed) and pull image
  id: docker-pull
  uses: ./.github/actions/docker_login_and_pull
  with:
    docker-image: amd_quark:latest-rocm6.4-base-py3.12-torch2.9.0-onnxruntime1.22.2-ubuntu22.04
```

### Using the Output

The normalized image name is available via the `image` output:

```yaml
- name: Configure Docker login (when needed) and pull image
  id: docker-pull
  uses: ./.github/actions/docker_login_and_pull
  with:
    docker-image: ${{ inputs.docker-image }}

- name: Run tests in Docker container
  run: |
    docker run --rm ${{ steps.docker-pull.outputs.image }} python -m pytest
```

### With Workflow Inputs

```yaml
- name: Configure Docker login (when needed) and pull image
  id: docker-pull
  uses: ./.github/actions/docker_login_and_pull
  with:
    docker-image: ${{ inputs.docker-image }}
```

## Inputs

| Input | Required | Description |
|-------|----------|-------------|
| `docker-image` | Yes | Docker image name to pull. The image name will be normalized (removing hyphens after 'rocm' or 'ubuntu' prefixes). |
| `registry` | No | Docker registry URL (e.g., `registry.example.com`). If not provided, image will be pulled from Docker Hub. |
| `username` | No | Username for Docker registry authentication. Required if registry is provided. |
| `secret` | No | Password or token for Docker registry authentication. Required if registry is provided. |

## Outputs

| Output | Description |
|--------|-------------|
| `image` | Normalized Docker image name that was pulled. This is the image name after processing (e.g., `rocm6.4` becomes `rocm64`). |

## Authentication

If all three authentication inputs (`registry`, `username`, `secret`) are provided, the action will:

1. Log in to the private registry
2. Pull the image from the private registry
3. Tag it with the normalized image name for local use

If any authentication input is missing, the action will pull the image directly from Docker Hub (or the default registry).

## Examples

### Pulling from Private Registry

When registry credentials are provided:

```yaml
- name: Configure Docker login (when needed) and pull image
  id: docker-pull
  uses: ./.github/actions/docker_login_and_pull
  with:
    docker-image: amd_quark:latest-rocm-6.4-base-py3.12
    registry: ${{ secrets.XCOARTIFACTORY_REGISTRY }}
    username: ${{ secrets.XCOARTIFACTORY_USERNAME }}
    secret: ${{ secrets.XCOARTIFACTORY_SECRET }}

# The image will be pulled from the private registry and tagged locally
- name: Use the image
  run: docker run ${{ steps.docker-pull.outputs.image }} echo "Hello"
```

### Pulling from Public Registry

When registry credentials are not provided:

```yaml
- name: Configure Docker login (when needed) and pull image
  id: docker-pull
  uses: ./.github/actions/docker_login_and_pull
  with:
    docker-image: ubuntu:22.04

# The image will be pulled directly from Docker Hub
- name: Use the image
  run: docker run ${{ steps.docker-pull.outputs.image }} echo "Hello"
```

### Image Name Normalization

The action normalizes image names by removing hyphens after 'rocm' or 'ubuntu' prefixes:

- Input: `amd_quark:latest-rocm-6.4-base` → Output: `amd_quark:latest-rocm64-base`
- Input: `amd_quark:latest-ubuntu-22.04` → Output: `amd_quark:latest-ubuntu2204`

This normalization ensures consistent image naming across different workflow configurations.

## How It Works

1. **Image Name Normalization**: The action processes the input image name using a sed command to remove hyphens after 'rocm' or 'ubuntu' prefixes.

2. **Credential Detection**: The action checks if all three authentication inputs (`registry`, `username`, `secret`) are provided.

3. **Private Registry Flow** (when credentials are available):
   - Logs in to the private registry using the provided credentials
   - Pulls the image from the private registry
   - Tags the image with the normalized name for local use

4. **Public Registry Flow** (when credentials are missing):
   - Pulls the image directly from Docker Hub or the default registry

5. **Output**: The normalized image name is exposed as the `image` output for use in subsequent workflow steps.

## Notes

- The action requires Docker to be available in the runner environment
- Registry credentials should be passed as inputs (typically from workflow secrets)
- The action handles both authenticated and unauthenticated Docker pulls gracefully
- Image normalization ensures consistent naming regardless of input format
- For security, always pass sensitive credentials (registry, username, secret) from workflow secrets rather than hardcoding them

## See Also

- [GitHub Actions: Docker](https://docs.github.com/en/actions/publishing-packages/publishing-docker-images)
- [Docker Login Documentation](https://docs.docker.com/engine/reference/commandline/login/)
