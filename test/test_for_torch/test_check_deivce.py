
#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import os
def test_check_scale_mm_is_available():
    cuda_env = "CUDA_VISIBLE_DEVICES"
    hip_env = "HIP_VISIBLE_DEVICES"

    original_cuda = os.environ.get(cuda_env, None)
    original_hip = os.environ.get(hip_env, None)
    os.environ[cuda_env] = ""
    os.environ[hip_env] = ""
    from quark.torch.export.api import check_scale_mm_is_available
    # To address https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/issues/2030
    # We simulate GPU-less devices by changing environment variables.
    # But once torch is imported, subsequent changes to the env are invalidated.
    scale_mm_is_available = check_scale_mm_is_available()

    if original_cuda is None:
        del os.environ[cuda_env]
    else:
        os.environ[cuda_env] = original_cuda

    if original_hip is None:
        del os.environ[hip_env]
    else:
        os.environ[hip_env] = original_hip
