#!/usr/bin/env python3

# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

# Keep annotations lazy so PEP 604 unions (int | None) don't fail to import
# under the older host Python (e.g. 3.8 on the Ubuntu 20.04 runners) that runs
# this helper outside the build container.
from __future__ import annotations

import argparse
import logging
import os
import re
import subprocess


def get_rocm_device_count() -> int:
    """Parses the output of `rocm-smi --alldevices` using a regex and returns the number of ROCm devices.

    E.g., The following `rocm-smi --alldevices` on a MI300 server should return 8:

    ============================================= ROCm System Management Interface =============================================
    ======================================================= Concise Info =======================================================
    Device  Node  IDs              Temp        Power     Partitions          SCLK     MCLK     Fan  Perf  PwrCap  VRAM%  GPU%
                  (DID,     GUID)  (Junction)  (Socket)  (Mem, Compute, ID)
    ============================================================================================================================
    0       4     0x74a1,   28851  62.0°C      463.0W    NPS1, SPX, 0        1956Mhz  1300Mhz  0%   auto  750.0W  73%    96%
    1       5     0x74a1,   23018  57.0°C      207.0W    NPS1, SPX, 0        2091Mhz  900Mhz   0%   auto  750.0W  80%    4%
    2       3     0x74a1,   29122  45.0°C      130.0W    NPS1, SPX, 0        132Mhz   900Mhz   0%   auto  750.0W  0%     0%
    3       2     0x74a1,   22683  44.0°C      127.0W    NPS1, SPX, 0        132Mhz   900Mhz   0%   auto  750.0W  0%     0%
    4       8     0x74a1,   53458  64.0°C      710.0W    NPS1, SPX, 0        1819Mhz  1300Mhz  0%   auto  750.0W  79%    94%
    5       9     0x74a1,   63883  53.0°C      184.0W    NPS1, SPX, 0        2095Mhz  900Mhz   0%   auto  750.0W  68%    0%
    6       7     0x74a1,   53667  64.0°C      270.0W    NPS1, SPX, 0        2086Mhz  1300Mhz  0%   auto  750.0W  74%    94%
    7       6     0x74a1,   63738  53.0°C      407.0W    NPS1, SPX, 0        2015Mhz  1300Mhz  0%   auto  750.0W  68%    34%
    ============================================================================================================================
    =================================================== End of ROCm SMI Log ====================================================

    and it returns like this on a MI210 server with one gpu card:

    ====================================== ROCm System Management Interface ======================================
    ================================================ Concise Info ================================================
    Device  [Model : Revision]    Temp    Power  Partitions      SCLK    MCLK     Fan  Perf  PwrCap  VRAM%  GPU%
            Name (20 chars)       (Edge)  (Avg)  (Mem, Compute)
    ==============================================================================================================
    0       [0x0c34 : 0x02]       40.0°C  42.0W  N/A, N/A        800Mhz  1600Mhz  0%   auto  300.0W   18%   0%
            Instinct MI210
    ==============================================================================================================
    ============================================ End of ROCm SMI Log =============================================
    """
    try:
        # Run the rocm-smi command and capture the output
        result = subprocess.run(["rocm-smi", "--alldevices"], capture_output=True, text=True)
        output = result.stdout

        # Define the regex pattern to match device lines
        pattern = r"^([0-9]+)( +)(.*)([0-9]+)(%)( +)([0-9]+)(%)( +)$"

        # Find all lines matching the pattern
        matches = re.findall(pattern, output, re.MULTILINE)

        # The number of matches is the number of devices
        return len(matches)

    except Exception as e:
        logger.warning(
            "rocm-smi command not found. If this server has AMD GPU hardware, make sure the driver is installed and rocm-smi is in your PATH."
        )
        logger.debug(f"Detail: {e}")
    return 0


def get_nvidia_device_count() -> int:
    """Parses the output of `nvidia-smi -L` using a regex and returns the number of NVIDIA devices.

    E.g.,: The following `nvidia-smi -L` on a H100 server should return 8:

    GPU 0: NVIDIA H100 80GB HBM3 (UUID: GPU-e90c741a-d715-5349-34f8-5efc8cd486e5)
    GPU 1: NVIDIA H100 80GB HBM3 (UUID: GPU-6f6e1307-5124-f357-249e-1ed22acc1f66)
    GPU 2: NVIDIA H100 80GB HBM3 (UUID: GPU-ee02afce-d947-3a66-ae90-e86d42ebfe3c)
    GPU 3: NVIDIA H100 80GB HBM3 (UUID: GPU-4d424bf4-d341-8143-c88d-53415e7d3638)
    GPU 4: NVIDIA H100 80GB HBM3 (UUID: GPU-08577621-38f5-6902-5d4f-ccb90c71af24)
    GPU 5: NVIDIA H100 80GB HBM3 (UUID: GPU-ab780a64-9127-8011-5911-4abc16c64f2f)
    GPU 6: NVIDIA H100 80GB HBM3 (UUID: GPU-b0df1060-a857-6d27-a5ab-95c2c56a2c66)
    GPU 7: NVIDIA H100 80GB HBM3 (UUID: GPU-49f7ab5f-866a-185b-15fe-1aad7ec69fd7)
    """
    try:
        # Run the nvidia-smi command and capture the output
        result = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
        output = result.stdout

        # Define the regex pattern to match device lines
        pattern = r"^(GPU [0-9]+:)(.*)$"

        # Find all lines matching the pattern
        matches = re.findall(pattern, output, re.MULTILINE)

        # The number of matches is the number of devices
        return len(matches)

    except Exception as e:
        logger.warning(
            "nvidia-smi command not found. If this server has NVIDIA GPU hardware, make sure the driver is installed and nvidia-smi is in your PATH."
        )
        logger.debug(f"Detail: {e}")
    return 0


def get_gpu_count() -> int:
    """Returns the number of GPUs for either AMD or NVidia hardware."""

    gpu_count = get_rocm_device_count()
    if gpu_count == 0:
        gpu_count = get_nvidia_device_count()
    return gpu_count


def get_stride(required_gpus: int, gpu_count: int | None = None) -> int:
    """Returns the stride based on the required_gpus and gpu_count.

    When gpu_count is not specified, the system is queried to fetch GPU count.
    The stride is truncated to int when gpu_count is not divisible by required_gpus.
    """
    if required_gpus == 0:
        return 0
    gpu_count = gpu_count or get_gpu_count()
    return int(gpu_count / required_gpus)


def get_gpu_id_from_runner_name() -> str:
    """Returns the GPU ID from the RUNNER_NAME environment variable.

    RUNNER_NAME is formed as <HOSTNAME>-<RUNNER_ID_NUMBER>, where RUNNER_ID_NUMBER >= 1.
    Because GPU ID is 0-index, -1 is subtracted from RUNNER_ID_NUMBER to get the GPU ID.

    E.g. For RUNNER_NAME="xcomx300-1-8", HOSTNAME=xcomx300-1 and RUNNER_ID_NUMBER=8, and GPU ID is 7.
    """

    # Capture the runner name from the environment variable
    runner_name = os.environ.get("RUNNER_NAME")

    if runner_name:
        match = re.search(r"(.*)(-)([0-9]+)", runner_name)
        if match:
            gpu_id = int(match.group(3)) - 1

            if gpu_id < 0:
                raise RuntimeError(
                    "The Runner ID (aka the ending '-NNN' prefix from RUNNER_NAMER) must be greater than or equal to 1!"
                )

        else:
            raise RuntimeError(
                "RUNNER_NAME environment variable does not match the expected pattern <HOSTNAME>-<RUNNER_ID_NUMBER>!"
            )
    else:
        raise RuntimeError("RUNNER_NAME environment variable not found. Are you running it from Github Actions?")

    return gpu_id


def generate_gpu_ids(required_gpus: int, stride: int | None = 1) -> list[int]:
    """Generate the #required_gpus number of GPU ID values to be set by the caller as CUDA_VISIBLE_DEVICE environment variable.

    When there are no GPUs, [] is returned.
    When the GPU ID is higher than GPU Count, the modulo is used to compute the proper GPU ID with 'gpu_id % gpu_count'.
    When the GPU ID is lower than GPU Count, the modulo is used to compute the proper GPU ID with 'gpu_id -1'.

    Args:
        required_gpus: Number of required GPUs to assign.
        stride: When required_gpus>1, stride is added for each next GPU ID that is required.
    Returns:
        A list of GPU IDs. It can be an empty list or up to required_gpus number of GPU IDs.
    """

    stride = stride or 1

    # Get GPU system info
    gpu_count = get_rocm_device_count()
    if gpu_count == 0:
        gpu_count = get_nvidia_device_count()
    logger.info(f"Detected {gpu_count} GPU devices.")

    # Get Github Runner info
    gpu_id = get_gpu_id_from_runner_name()
    logger.info(f"Current device id by runner name is {gpu_id}.")

    # Basic input validation
    if gpu_count == 0:
        logger.info("WARNING: No GPU was detected. Returning []")
        return []
    if required_gpus == 0:
        logger.info("WARNING: No GPU required. Returning []")
        return []
    if gpu_count < required_gpus:
        logger.info(
            f"WARNING: The detected GPU count {gpu_count} is lower than the required GPU count {required_gpus}."
        )

    # Assign GPU IDs
    gpu_ids = []
    while len(gpu_ids) < required_gpus:
        gpu_id = gpu_id % gpu_count
        if gpu_id in gpu_ids and len(gpu_ids) < required_gpus:
            logger.info(
                f"WARNING: It was possible to assign only {len(gpu_ids)} out of {required_gpus} requested GPU IDs."
            )
            break
        else:
            gpu_ids.append(gpu_id)
            gpu_id += stride

    return gpu_ids


if __name__ == "__main__":
    log_level = os.environ.get("LOG_LEVEL", "WARNING").upper()
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=log_level)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--required-gpus",
        help="Number of GPU devices that is required to be assigned. Required for actions 'generate_gpu_ids' and 'get_stride'.",
        required=False,
        type=int,
        default=1,
    )
    parser.add_argument(
        "--stride",
        help="Stride to find the next GPU device when multiple GPUs are required to be assigned. Optional for action 'generate_gpu_ids'.",
        required=False,
        type=int,
        default=1,
    )
    parser.add_argument(
        "--action",
        help="Select which action this script will execute. One of ",
        required=False,
        choices=["get_gpu_count", "generate_gpu_ids", "get_stride"],
        default="generate_gpu_ids",
    )
    args = parser.parse_args()

    # This script is typically used by shell scripts which depends on the value being printed as string
    # NOTE: The stdout will be used as return value by the caller, so this script should only print the expected result.
    #       That means the default log level for production must be WARNING so that nothing is printed but the expected result.
    if args.action == "get_gpu_count":
        gpu_count = get_gpu_count()
        print(gpu_count)
    elif args.action == "get_stride":
        gpu_count = get_gpu_count()
        stride = get_stride(required_gpus=args.required_gpus)
        print(stride)
    elif args.action == "generate_gpu_ids":
        gpu_ids = generate_gpu_ids(required_gpus=args.required_gpus, stride=args.stride)
        print(",".join(map(str, gpu_ids)))
