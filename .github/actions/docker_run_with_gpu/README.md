# Docker Run with GPU Support

A reusable GitHub Actions composite action that standardizes Docker container execution with automatic GPU flag configuration for CPU, CUDA, and ROCm accelerators.

## Overview

This action provides a consistent way to run Docker containers across all GitHub Actions workflows. It automatically configures GPU flags based on the accelerator type and supports flexible specification of environment variables, volumes, and additional flags.

## Features

- **Automatic GPU Configuration**: Automatically applies the correct GPU flags based on accelerator type
  - **ROCm**: `--device=/dev/kfd --device=/dev/dri --group-add 1 --group-add 2`
  - **CUDA**: `--gpus all`
  - **CPU**: No GPU flags
- **Standard Docker Flags**: Automatically applies common flags:
  - `--rm`: Automatically remove container when it exits
  - `--network=host`: Use host network mode
  - `--ipc=host`: Use host IPC namespace
  - `--cap-add=SYS_PTRACE`: Add SYS_PTRACE capability
  - `--security-opt seccomp=unconfined`: Disable seccomp filtering
  - `--shm-size`: Configurable shared memory size (default: 16G)
- **Flexible Input Formats**: Supports both YAML list format and plain multi-line strings for environment variables and volumes
- **Debug Output**: Prints the constructed Docker command for debugging

## Inputs

| Input | Required | Default | Description |
|-------|----------|---------|-------------|
| `docker-image` | Yes | - | Docker image to run (e.g., `rocm/pytorch:rocm6.4.4_ubuntu22.04_py3.10_pytorch_release_2.7.1`) |
| `command` | Yes | - | Command to execute inside the Docker container |
| `accelerator-version` | Yes | - | Accelerator type and optional version. Format: `<accelerator>[-<version>]` (e.g., `cpu`, `cuda`, `rocm`, `cuda-12.1`, `rocm-6.4`). Only the base accelerator name (before `-`) is used to determine GPU flags. |
| `env-vars` | No | `""` | Environment variables to pass to docker run as `-e` flags. Can be specified as a YAML list or multi-line string. Format: `KEY=value` (one per line or list item) |
| `volumes` | No | `""` | Volume mounts to pass to docker run as `-v` flags. Can be specified as a YAML list or multi-line string. Format: `host:container` (one per line or list item) |
| `extra-flags` | No | `""` | Additional flags to pass directly to docker run (e.g., `--group-add 100 --user 1000`). These are appended after GPU flags. |
| `shm-size` | No | `16G` | Shared memory size for docker run |

## Usage Examples

### Basic Usage

```yaml
- name: Run tests in Docker container
  uses: ./.github/actions/docker_run_with_gpu
  with:
    docker-image: rocm/pytorch:rocm6.4.4_ubuntu22.04_py3.10_pytorch_release_2.7.1
    command: "bash -c 'cd ${{github.workspace}} && pytest test/'"
    accelerator-version: rocm-6.4
```

### With Environment Variables and Volumes (Multi-line Format)

```yaml
- name: Run regression tests
  uses: ./.github/actions/docker_run_with_gpu
  with:
    docker-image: ${{ steps.docker-pull.outputs.image }}
    command: "bash -c '${{github.workspace}}/tools/ci/run_tests.sh'"
    accelerator-version: rocm-6.4
    volumes: |
      /scratch:/scratch
      /group/amdneuralopt:/group/amdneuralopt
    env-vars: |
      HF_HOME=/group/amdneuralopt/huggingface/
      CUDA_VISIBLE_DEVICES=${{ steps.select_gpus.outputs.ids }}
      LOCAL_MODEL_CACHE=/group/amdneuralopt/
      LOCAL_DATA_CACHE=/group/amdneuralopt/datasets/
```

### With Environment Variables and Volumes (YAML List Format)

```yaml
- name: Run regression tests
  uses: ./.github/actions/docker_run_with_gpu
  with:
    docker-image: ${{ steps.docker-pull.outputs.image }}
    command: "bash -c '${{github.workspace}}/tools/ci/run_tests.sh'"
    accelerator-version: rocm-6.4
    volumes: |
      - /scratch:/scratch
      - /group/amdneuralopt:/group/amdneuralopt
    env-vars: |
      - HF_HOME=/group/amdneuralopt/huggingface/
      - CUDA_VISIBLE_DEVICES=${{ steps.select_gpus.outputs.ids }}
      - LOCAL_MODEL_CACHE=/group/amdneuralopt/
```

### CUDA Accelerator

```yaml
- name: Run CUDA tests
  uses: ./.github/actions/docker_run_with_gpu
  with:
    docker-image: nvidia/cuda:12.1.0-runtime-ubuntu22.04
    command: "bash -c 'python test_cuda.py'"
    accelerator-version: cuda-12.1
    env-vars: |
      CUDA_VISIBLE_DEVICES=0
```

### CPU-Only (No GPU)

```yaml
- name: Run CPU-only tests
  uses: ./.github/actions/docker_run_with_gpu
  with:
    docker-image: ubuntu:22.04
    command: "bash -c 'python test_cpu.py'"
    accelerator-version: cpu
```

### With Extra Flags

```yaml
- name: Run with custom flags
  uses: ./.github/actions/docker_run_with_gpu
  with:
    docker-image: rocm/pytorch:rocm6.4.4_ubuntu22.04_py3.10_pytorch_release_2.7.1
    command: "bash -c 'pytest test/'"
    accelerator-version: rocm-6.4
    extra-flags: "--group-add 100 --user 1000"
```

### Custom Shared Memory Size

```yaml
- name: Run with custom shm-size
  uses: ./.github/actions/docker_run_with_gpu
  with:
    docker-image: rocm/pytorch:rocm6.4.4_ubuntu22.04_py3.10_pytorch_release_2.7.1
    command: "bash -c 'pytest test/'"
    accelerator-version: rocm-6.4
    shm-size: "32G"
```

## Accelerator Types

The action supports the following accelerator types:

| Accelerator | Format | GPU Flags Applied |
|-------------|--------|-------------------|
| CPU | `cpu` | None |
| CUDA | `cuda` or `cuda-<version>` (e.g., `cuda-12.1`) | `--gpus all` |
| ROCm | `rocm` or `rocm-<version>` (e.g., `rocm-6.4`) | `--device=/dev/kfd --device=/dev/dri --group-add 1 --group-add 2` |

**Note**: The version suffix (e.g., `-6.4` in `rocm-6.4`) is ignored when determining GPU flags. Only the base accelerator name is used.

## Supported Platforms

- Linux runners (Ubuntu)
- Windows runners (PowerShell support may be added in the future)

## Notes

- **Environment Variable Format**: Each environment variable must be in the format `KEY=value`. The action will automatically add the `-e` flag for each variable.
- **Volume Format**: Each volume mount must be in the format `host:container`. The action will automatically add the `-v` flag for each volume.
- **YAML List Support**: The action automatically handles YAML list format by stripping leading `-` characters and trimming whitespace, so both formats work seamlessly.
- **Command Execution**: The command is executed as-is inside the container. Use `bash -c` if you need shell features like variable expansion or multiple commands.
- **Debug Output**: The action prints the full Docker command before execution, which is useful for debugging.

## Example: Complete Workflow Step

```yaml
jobs:
  test:
    runs-on: [ROCm]
    steps:
      - name: Checkout code
        uses: actions/checkout@v4

      - name: Pull Docker image
        id: docker-pull
        uses: ./.github/actions/docker_login_and_pull
        with:
          docker-image: amd_quark:latest-rocm-6.4-base-py3.12-torch2.9.0-onnxruntime1.22.2-ubuntu-22.04

      - name: Select GPUs
        id: select_gpus
        uses: ./.github/actions/select_gpus
        with:
          required-gpus: 1

      - name: Run unit tests
        uses: ./.github/actions/docker_run_with_gpu
        with:
          docker-image: ${{ steps.docker-pull.outputs.image }}
          command: "bash -c 'cd ${{github.workspace}} && pytest test/ -v'"
          accelerator-version: rocm-6.4
          volumes: |
            /scratch:/scratch
            /group/amdneuralopt:/group/amdneuralopt
          env-vars: |
            CUDA_VISIBLE_DEVICES=${{ steps.select_gpus.outputs.ids }}
            HF_HOME=/group/amdneuralopt/huggingface/
            LOCAL_MODEL_CACHE=/group/amdneuralopt/
```

## See Also

- [GitHub Actions Composite Actions Documentation](https://docs.github.com/en/actions/creating-actions/creating-a-composite-action)
- [Docker Run Documentation](https://docs.docker.com/engine/reference/commandline/run/)
