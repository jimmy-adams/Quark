#!/usr/bin/env python3

import os
import re
import subprocess

def set_output(name: str, val: str) -> None:
    # if the version of runner is higher than 2.297.0, will use 'GITHUB_OUTPUT', otherwise it will use 'set-output name'.
    # more details: https://github.blog/changelog/2022-10-11-github-actions-deprecating-save-state-and-set-output-commands/
    if os.getenv("GITHUB_OUTPUT"):
        with open(str(os.getenv("GITHUB_OUTPUT")), "a") as env:
            print(f"{name}={val}", file=env)
    else:
        print(f"::set-output name={name}::{val}")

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
        result = subprocess.run(
            ["rocm-smi", "--alldevices"], capture_output=True, text=True
        )
        output = result.stdout

        # Define the regex pattern to match device lines
        pattern = r"^([0-9]+)( +)(.*)([0-9]+)(%)( +)([0-9]+)(%)( +)$"

        # Find all lines matching the pattern
        matches = re.findall(pattern, output, re.MULTILINE)

        # The number of matches is the number of devices
        return len(matches)

    except Exception as e:
        print(
            "rocm-smi command not found. If this server has AMD GPU hardware, make sure the driver is installed and rocm-smi is in your PATH."
        )
        print(f"Detail: {e}")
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
        print(
            "nvidia-smi command not found. If this server has NVIDIA GPU hardware, make sure the driver is installed and nvidia-smi is in your PATH."
        )
        print(f"Detail: {e}")
    return 0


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
        raise RuntimeError(
            "RUNNER_NAME environment variable not found. Are you running it from Github Actions?"
        )

    return gpu_id

def generate_CUDA_VISIVLE_DEVICES_value() -> int:
    """Generate the CUDA_VISIBLE_DEVICES value to be set by the caller as environment variable.

    When there are no GPUs, -1 is returned.
    When the GPU ID is higher than GPU Count, the modulo is used to compute the proper GPU ID with 'gpu_id % gpu_count'.
    When the GPU ID is lower than GPU Count, the modulo is used to compute the proper GPU ID with 'gpu_id -1'.
    """
    gpu_count = get_rocm_device_count()
    if gpu_count == 0:
        gpu_count = get_nvidia_device_count()

    gpu_id = get_gpu_id_from_runner_name()


    if gpu_count == 0:
        print("WARNING: No GPU was detected. Returning -1 as GPU ID")
        return -1
    elif gpu_id >= gpu_count:
        print(f"WARNING: The detected GPU ID {gpu_id} is higher than the GPU count {gpu_count}."
              f"Returning CUDA_VISIBLE_DEVICES={gpu_id % gpu_count} modulo {gpu_id % gpu_count} as GPU ID.")
        gpu_id = gpu_id % gpu_count
    else:
        print(f"WARNING: The detected GPU ID {gpu_id} is lower than the GPU count {gpu_count}."
              f"Returning CUDA_VISIBLE_DEVICES={gpu_id} modulo {gpu_id} as GPU ID.")
    return gpu_id

if __name__ == "__main__":
    device_id = generate_CUDA_VISIVLE_DEVICES_value()
    set_output("CUDA_VISIBLE_DEVICES", str(device_id) if device_id > -1 else "")
