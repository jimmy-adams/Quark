#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import sys

# Skip collecting all tests in this directory if Python > 3.12
# brevitas does not support Python 3.13+
# This must be done at collection time since brevitas imports fail on Python 3.13+
# https://github.com/Xilinx/brevitas/issues/1450
collect_ignore_glob = ["test_*.py"] if sys.version_info >= (3, 13) else []
