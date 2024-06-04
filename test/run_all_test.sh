#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

pytest -s
pytest_exit_code=$?


echo "exit run_all_test.sh with the status of pytest: $pytest_exit_code"
exit $pytest_exit_code
