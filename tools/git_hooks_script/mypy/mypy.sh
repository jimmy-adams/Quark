#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

#!/bin/bash

# cd $1/quark
mypy  -p quark --config-file ./tools/git_hooks_script/mypy/mypy.ini
mypy  -p examples --config-file ./tools/git_hooks_script/mypy/mypy.ini
status=$?

if [ "$2" = "PUSH" ]; then
    if [ $status -ne 0 ]; then
        echo "Error: mypy type checking failed. Please fix the errors before push."
        exit 1
    fi
fi
