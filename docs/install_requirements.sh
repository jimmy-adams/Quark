#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

pip install -r source/sphinx/requirements.txt
pip install sphinx==7.3.7
pip install sphinx-autoapi==3.0.0
echo "sphinx installed successfully."
echo "sphinx version is:"
sphinx-build --version
