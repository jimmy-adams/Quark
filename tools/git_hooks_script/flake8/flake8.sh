#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

flake8 $1/quark/ --config=$1/tools/git_hooks_script/flake8/flake8_config
flake8 $1/examples/ --config=$1/tools/git_hooks_script/flake8/flake8_config
status=$?

if [ "$2" = "PUSH" ]; then
    if [ $status -ne 0 ]; then
        echo "Error: flake8 check failed. Please fix the errors before committing."
        exit 1
    fi
fi
