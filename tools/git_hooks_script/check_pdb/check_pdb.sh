#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

python $1/tools/git_hooks_script/check_pdb/check_pdb.py $1
has_pdb=$?
if [ "$2" = "PUSH" ]; then
    if [ ${has_pdb} -ne 0 ]; then
        exit 1
    fi
fi
