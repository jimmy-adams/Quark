#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

yapf -i -r --style='{based_on_style: pep8, column_limit: 120}'  $1/quark
yapf -i -r --style='{based_on_style: pep8, column_limit: 120}'  $1/examples
