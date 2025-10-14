#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import os

# Selects the Q/DQ/QDQ implementation to use with mxfp4.
# Available: "hip", "triton". Default is "hip".
QUARK_MXFP4_IMPL = os.environ.get("QUARK_MXFP4_IMPL", "hip")
