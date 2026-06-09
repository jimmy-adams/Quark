# Building Quark Docker Images

This directory contains tools for building and publishing Docker images for Quark.

## Official Quark Docker Images

Quark team creates and publishes different images for development or production environments on different hardware, such as CPU, ROCm and/or CUDA.

The `devel` images may have Quark installed from source and extra packages are installed to allow unit tests and end-to-end examples to be quickly executed. The `runtime` environment is similar to `devel`, but it doesn't have extra packages used for testing or development. The `base` images are similar to `runtime`, but it doesn't have quark installed and are mostly use by CI with custom quark installation.

The official images are hosted at https://xcoartifactory.xilinx.com:443/artifactory/uai-docker-local/ and are listed below:

* amd_quark:0.8.1-rocm6.2.4-runtime-py3.11-torch2.6.0-onnxruntime1.22.0-ubuntu22.04     # Official Quark 0.8.1 release installed on a runtime image for ROCm 6.2.4, Python 3.11, PyTorch 2.6.0, ONNX Runtime 1.22.0 and Ubuntu 22.04
* amd_quark:0.8.1-cuda11.8.0-runtime-py3.11-torch2.6.0-onnxruntime1.22.0-ubuntu22.04    # Official Quark 0.8.1 release installed on a runtime image for CUDA 11.8.0, Python 3.11, PyTorch 2.6.0, ONNX Runtime 1.22.0 and Ubuntu 22.04
* amd_quark:0.8.1-cpu-runtime-py3.11-torch2.6.0-onnxruntime1.22.0-ubuntu22.04           # Official Quark 0.8.1 release installed on a runtime image for CPU-only, Python 3.11, PyTorch 2.6.0, ONNX Runtime 1.22.0 and Ubuntu 22.04

To pull an official image, e.g., amd_quark:0.8.1-rocm6.2.4-runtime-py3.11-torch2.6.0-onnxruntime1.22.0-ubuntu22.04, run the following:

```shell
docker login xcoartifactory.xilinx.com/uai-docker-local
docker pull xcoartifactory.xilinx.com/uai-docker-local/amd_quark:0.8.1-rocm6.2.4-runtime-py3.11-torch2.6.0-onnxruntime1.22.0-ubuntu22.04
```

In addition, non-official (development) images are also hosted for debugging/testing purposes:

* amd_quark:YYYYMMDD-rocm7.1-devel-py3.11-torch2.10.0-onnxruntime1.22.2-ubuntu22.04   # Nightly development image with Quark latest main branch build from MM/DD/YYYY for ROCm 7.1, Python 3.11, PyTorch 2.10.0, ONNX Runtime 1.22.2 and Ubuntu 22.04
* amd_quark:YYYYMMDD-cuda12.6.3-devel-py3.11-torch2.10.0-onnxruntime1.22.2-ubuntu22.04  # Nightly development image with Quark latest main branch build from MM/DD/YYYY for CUDA 12.6.3, Python 3.11, PyTorch 2.10.0, ONNX Runtime 1.22.2 and Ubuntu 22.04
* amd_quark:YYYYMMDD-cpu-devel-py3.11-torch2.10.0-onnxruntime1.22.2-ubuntu22.04         # Nightly development image with Quark latest main branch build from MM/DD/YYYY for CPU-only, Python 3.11, PyTorch 2.10.0, ONNX Runtime 1.22.2 and Ubuntu 22.04

To pull a non-official image, e.g., amd_quark:20250515-rocm7.1-devel-py3.11-torch2.10.0-onnxruntime1.22.2-ubuntu22.04, run the following:

```shell
docker login xcoartifactory.xilinx.com/uai-docker-local
docker pull xcoartifactory.xilinx.com/uai-docker-local/amd_quark:20250515-rocm7.1-devel-py3.11-torch2.10.0-onnxruntime1.22.2-ubuntu22.04
```

Lastly, for CI usage, the following images without Quark installed are available:

* amd_quark:YYYYMMDD-rocm7.1-base-py3.11-torch2.10.0-onnxruntime1.22.2-ubuntu22.04         # Nightly image base build without Quark from MM/DD/YYYY for ROCm 7.1, Python 3.11, PyTorch 2.10.0, ONNX Runtime 1.22.2 and Ubuntu 22.04
* amd_quark:YYYYMMDD-cuda12.6.3-base-py3.11-torch2.10.0-onnxruntime1.22.2-ubuntu22.04        # Nightly image base build without Quark from MM/DD/YYYY for CUDA 12.6.3, Python 3.11, PyTorch 2.10.0, ONNX Runtime 1.22.2 and Ubuntu 22.04
* amd_quark:YYYYMMDD-cpu-base-py3.11-torch2.10.0-onnxruntime1.22.2-ubuntu22.04               # Nightly image base build without Quark from MM/DD/YYYY for cpu-ONLY, Python 3.11, PyTorch 2.10.0, ONNX Runtime 1.22.2 and Ubuntu 22.04

To pull a CI image (without Quark), e.g., amd_quark:20250515-rocm7.1-base-py3.11-torch2.10.0-onnxruntime1.22.2-ubuntu22.04, run the following:

```shell
docker login xcoartifactory.xilinx.com/uai-docker-local
docker pull xcoartifactory.xilinx.com/uai-docker-local/amd_quark:20250515-rocm7.1-base-py3.11-torch2.10.0-onnxruntime1.22.2-ubuntu22.04
```

## Tools Overview

This directory contains two main Python modules:

* **`manage_docker_image.py`**: Main script for building, pushing, listing, and deleting Docker images. It handles the complete workflow from building images to publishing them to registries.

* **`json_parser.py`**: Configuration parser that reads `supported_images.json` to validate build parameters and determine appropriate Dockerfile templates and base images. It provides functions to query supported combinations of OS versions, accelerators, Python versions, PyTorch versions, and ONNX Runtime versions.

## Building a Docker Image

The `manage_docker_image.py` script automates the process of building a Docker image for Quark. It uses different template Dockerfiles for different environments (e.g., `images/Dockerfile.cpu`, `images/Dockerfile.cuda` and `images/Dockerfile.rocm`) and allows customization through command-line arguments.

The script uses `supported_images.json` to validate that the specified combination of OS, accelerator, Python, PyTorch, and ONNX Runtime versions is supported. Use `--list-supported-images` to see all available combinations.

### Usage

```shell
python manage_docker_image.py --help

usage: manage_docker_image.py [-h] [--list-supported-images] [--list-remote-images] [--os-version OS_VERSION] [--accelerator-version ACCELERATOR_VERSION] [--image-type {base,devel,runtime}] [--python-version PYTHON_VERSION] [--pytorch-version PYTORCH_VERSION]
                              [--onnxruntime-version ONNXRUNTIME_VERSION] [--quark-version QUARK_VERSION] [--quark-from-source] [--git-token GIT_TOKEN] [--git-token-from-env GIT_TOKEN_FROM_ENV] [--image-name IMAGE_NAME] [--image-version IMAGE_VERSION] [--no-cache] [--docker-registry DOCKER_REGISTRY]
                              [--docker-username DOCKER_USERNAME] [--docker-credentials-from-env] [--docker-secret DOCKER_SECRET] [--push] [--skip-build] [--save-image-name-to-file SAVE_IMAGE_NAME_TO_FILE] [--delete DELETE] [--delete-older-than DELETE_OLDER_THAN]

Build Docker images for Quark.

options:
  -h, --help            show this help message and exit
  --list-supported-images
                        List supported images.
  --list-remote-images  List existing docker images on --docker-registry.
  --os-version OS_VERSION
                        Operating system for the image with its version (e.g., ubuntu-22.04). See options through --list-supported-images.
  --accelerator-version ACCELERATOR_VERSION
                        The accelerator with the specified runtime version following the format <accelerator>[-<version>]. (e.g. cpu, rocm-6.4, cuda-12.6.3). The cpu accelerator does not require version. See options through --list-supported-images.
  --image-type {base,devel,runtime}
                        Image type for the image (e.g., devel). One of base, devel, runtime. devel images include quark and extra packages for development and testing. runtime images do not include extra packages. base does not include quark nor extra packages.
  --python-version PYTHON_VERSION
                        Python version. Each --image-os --accelerator --image-type may have different Python support. See options through --list-supported-images.
  --pytorch-version PYTORCH_VERSION
                        Pytorch version. Each --image-os --accelerator --image-type may have different PyTorch support. See options through --list-supported-images.
  --onnxruntime-version ONNXRUNTIME_VERSION
                        ONNX Runtime version. Each --image-os --accelerator --image-type may have different ONNX Runtime support. See options through --list-supported-images.
  --quark-version QUARK_VERSION
                        Quark version to install when --image-type is not `base`. Git tag, branch or commit hash or Artifactory path are accepted (e.g. v0.8.1, main, release/0.8, 77342e1340).
  --quark-from-source   Install Quark from source instead of pip install from the artifactory server when --image-type is not `base`.
  --git-token GIT_TOKEN
                        Git token to use when --quark-version is specified. Either --git-token or --git-token-from-env must be specified.
  --git-token-from-env GIT_TOKEN_FROM_ENV
                        Environment variable name to read the git token from when --quark-version is specified. Either --git-token or --git-token-from-env must be specified.
  --image-name IMAGE_NAME
                        Image name for the docker image (e.g., amd_quark). Default is amd_quark
  --image-version IMAGE_VERSION
                        Version name for the new Docker image. It can be a Quark official release (e.g., 0.8.1) or a nightly release (e.g., devYYYYMMDD).
  --no-cache            Build the docker image from scratch instead of reusing docker layer cache.
  --docker-registry DOCKER_REGISTRY
                        Registry to store the image at. Default is xcoartifactory.xilinx.com/uai-docker-local
  --docker-username DOCKER_USERNAME
                        Optional: Username with permission to push the specified --tag to the --docker-registry
  --docker-credentials-from-env
                        Read the docker credentials (aka --docker-username and --docker-secret) from environment variables.
  --docker-secret DOCKER_SECRET
                        Optional: Username's secret/PAT to push the specified --tag to the --docker-registry
  --push                Optional: Push the image to the registry.
  --skip-build          Optional: Skip the docker build step. Must be used with --push --docker-username <username> --docker-secret <secret> or --save-image-name-to-file.
  --save-image-name-to-file SAVE_IMAGE_NAME_TO_FILE
                        Optional: Save the image name to the specified file. Useful to pass the image name to another script.
  --delete DELETE       Optional: Delete the specified image from the registry. Can be used with --delete-dolder-than to specify a date range for deletion in addition to the name pattern.
  --delete-older-than DELETE_OLDER_THAN
                        Optional: Delete the all images from the registry older than the specified date using format YYYY/MM/DD. Can be used with --delete to specify a name pattern for deletion in addition to the date.
  --tag-as-latest       Optional: Tag the built image as 'latest' in addition to the specified --image-version.
```

**Example:**

To build a Quark runtime image named amd_quark:<myusername> based on CPU, PyTorch 2.10.0, Python 3.11 and Ubuntu-22.04, run the following:

```shell
python manage_docker_image.py \
  --quark-from-source \
  --accelerator-version cpu \
  --image-type runtime \
  --os-version ubuntu-22.04 \
  --python-version 3.11 \
  --pytorch-version 2.10.0 \
  --onnxruntime-version 1.22.2 \
  --image-name amd_quark \
  --image-version `whoami` \
  --quark-version main
```

To build a Quark runtime image based on ROCm 7.1, PyTorch 2.10.0, Python 3.11 and Ubuntu 22.04, run the following:

```shell
python manage_docker_image.py \
  --quark-from-source \
  --accelerator-version rocm-7.1 \
  --image-type runtime \
  --os-version ubuntu-22.04 \
  --python-version 3.11 \
  --pytorch-version 2.10.0 \
  --onnxruntime-version 1.22.2 \
  --image-name amd_quark \
  --image-version `whoami` \
  --quark-version main
```

To build and tag an image as 'latest' in addition to the version tag:

```shell
python manage_docker_image.py \
  --quark-from-source \
  --accelerator-version cpu \
  --image-type runtime \
  --os-version ubuntu-22.04 \
  --python-version 3.11 \
  --pytorch-version 2.10.0 \
  --onnxruntime-version 1.22.2 \
  --image-name amd_quark \
  --image-version 0.8.1 \
  --quark-version v0.8.1 \
  --tag-as-latest \
  --push
```

To list existing remote images from xcoartifactory.xilinx.com

```shell
python manage_docker_image.py \
  --list-remote-images \
  --docker-registry xcoartifactory.xilinx.com \
  --docker-username=... \
  --docker-secret=...
```

To delete a Quark image named amd_quark/20250523-cpu-base-py3.11-torch2.10.0-ubuntu22.04 from xcoartifactory.xilinx.com/uai-docker-local:

```shell
python manage_docker_image.py \
  --delete uai-docker-local/amd_quark/20250523-cpu-base-py3.11-torch2.10.0-ubuntu22.04 \
  --docker-registry xcoartifactory.xilinx.com \
  --docker-username=... \
  --docker-secret=...
```

To delete Quark images older than 2025/05/27 from xcoartifactory.xilinx.com:

```shell
python manage_docker_image.py \
  --delete-older-than 2025/05/27  \
  --docker-registry xcoartifactory.xilinx.com \
  --docker-username=... \
  --docker-secret=...
```

To delete Quark images older than 2025/05/29 from xcoartifactory.xilinx.com which has amd_quark/*cpu-base in their name:

```shell
python manage_docker_image.py \
  --delete-older-than 2025/05/28  \
  --delete amd_quark/*cpu-base \
  --docker-registry xcoartifactory.xilinx.com \
  --docker-username=... \
  --docker-secret=...
```

## Dockerfile

The Dockerfile is a template used by the manage_docker_image.py script. It uses build arguments to customize the image:

* PYTHON_VERSION: Specified Python version to use on a quark-env conda environment
* PYTORCH_VERSION: Specified PyTorch version to use on a quark-env conda environment
* ONNXRUNTIME_VERSION: Specified ONNX Runtime version to use on a quark-env conda environment
* INCLUDE_QUARK_VERSION: Quark version to include in the image, when applicable.
* IMAGE_TYPE: images can be runtime, development or base.
* IS_QUARK_FROM_SOURCE: Whether to build Quark from source or install from Artifactory repository.
* BASE_IMAGE: Base OS for the image. It depends on the hardware in which the image will be executed (e.g. CPU, ROCm or CUDA).

The Dockerfile installs Miniforge, creates a conda environment named quark-env, and installs the Quark repository (when applicable). The default shell is `/bin/bash`, allowing you to enter the container and activate the conda environment.

## Logging

Both `manage_docker_image.py` and `json_parser.py` include comprehensive logging to help with debugging. The logging system uses Python's standard `logging` module with the following levels:

* **INFO** (default): Important operations and milestones (e.g., "Building docker image...", "Pushing image...")
* **DEBUG**: Detailed flow information including parameters, commands, and intermediate steps
* **WARNING**: Recoverable issues (e.g., image not found when deleting)
* **ERROR**: Failures and exceptions with context

To enable debug logging for detailed troubleshooting, set the `LOG_LEVEL` environment variable:

```shell
LOG_LEVEL=DEBUG python manage_docker_image.py --list-supported-images
```

The default log level is `INFO`, which provides useful information without excessive output. When debugging issues, setting `LOG_LEVEL=DEBUG` will show:

* All function entry points with parameters
* Command construction and execution details
* Configuration lookups and validation steps
* Dataflow through the execution paths
* Detailed error context

## Configuration File

The `supported_images.json` file defines all supported combinations of:

* Operating systems and versions (e.g., `ubuntu-22.04`)
* Accelerator types and versions (e.g., `cpu`, `rocm-6.4`, `cuda-12.6.3`)
* Image types (`base`, `runtime`, `devel`)
* Python versions (e.g., `3.11`, `3.12`, `3.13`)
* PyTorch versions (e.g., `2.10.0`, `2.11.0`)
* ONNX Runtime versions (e.g., `1.21.1`, `1.22.2`)

The `json_parser.py` module validates build parameters against this configuration and provides helper functions to query supported combinations. The `manage_docker_image.py` script automatically validates all parameters before building.

<!--
## License
Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
-->
