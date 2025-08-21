#!/usr/bin/env python

#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import os
import sys
from pathlib import Path

def check_init_files(root_dir, ignore_dirs):
    for dirpath, dirnames, filenames in os.walk(root_dir):
        if any(ignored in Path(dirpath).as_posix() for ignored in ignore_dirs):
            continue
        if '__init__.py' not in filenames:
            print(f"Missing __init__.py in folder: {dirpath}")
            return False
    return True

# root_directory = './quark'
# TODO: remove onnx_utils after submodule is removed. Internally tracked by #2791
ignore_directories = ['.mypy_cache', '.venv', '.git', '.pre-commit-cache',
                      'docs', '__pycache__', 'examples', 'test', 'tools',
                      'quark/experimental/cli/torch_llm/llm_ptq/models',
                      'quark/onnx/operators/custom_ops',
                      'quark/torch/kernel/hw_emulation/csrc',
                      'quark/torch/kernel/hw_emulation/compile_dir',
                      'quark_logs', 'amd_quark.egg-info', 'quark/contrib/onnx_utils']
# check_init_files(root_directory, ignore_directories)

start_dir = sys.argv[1]
if check_init_files(start_dir, ignore_directories):
    exit(0)
exit(1)
