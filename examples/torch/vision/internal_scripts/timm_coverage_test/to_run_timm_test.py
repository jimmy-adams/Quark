#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import argparse
import subprocess

import timm  # version 1.0.7

from quark.shares.utils.log import ScreenLogger

logger = ScreenLogger(__name__)

parser = argparse.ArgumentParser()
parser.add_argument("--gpus", type=str, default="0", help="gpu ids to be used for training, seperated by commas")
args, _ = parser.parse_known_args()


timeout_limit = 600
models = timm.list_models()
# with open('models.list', 'w') as f:
#     for model in models:
#         f.write(model + '\n')
timeout_model_list = []
for model in models:
    cmd = ["python", "timm_test.py", "--model", model, "--gpus", args.gpus]
    p = subprocess.Popen(cmd)
    try:
        p.wait(timeout_limit)
    except subprocess.TimeoutExpired:
        print(model + " timeout " + str(timeout_limit) + "s" + " !!!!!!!!!!!!")
        timeout_model_list.append(model)
        p.kill()
print(timeout_model_list)
