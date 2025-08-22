#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

# Run it with `python collect_env.py`

from torch.utils.collect_env import get_pip_packages, get_pretty_env_info, run

Additional_PIP_PATTERNS = {
    "accelerate",
    "datasets",
    "evaluate",
    "ninja",
    "protobuf",
    "sentencepiece",
    "transformers",
    "zstandard",
}


def main():
    # Basic env information for torch
    print("Collecting environment information...")
    output = get_pretty_env_info()
    print(output)

    # Additional pip package information for Quark
    pip_version, pip_list_output = get_pip_packages(run, Additional_PIP_PATTERNS)
    package_list = pip_list_output.split("\n")
    for package in package_list:
        print(f"[{pip_version}] {package}")


if __name__ == "__main__":
    main()
