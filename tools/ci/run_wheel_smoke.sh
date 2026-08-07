#!/bin/bash
#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# A pip constraints file pins the active env's torch+torchvision so
# ``pip install -r test/requirements.txt`` can't clobber the matrix-pinned
# ROCm/CUDA wheels (a swapped torch leaves torchvision ABI-mismatched).

set -e

wheel_path="${1}"
if [[ -z "${wheel_path}" ]]; then
    echo "ERROR: wheel_path (1st arg) must be set." >&2
    exit 1
fi

transformers_version="${2}"
if [[ -z "${transformers_version}" ]]; then
    echo "ERROR: transformers_version (2nd arg) must be set." >&2
    exit 1
fi

constraints_file=$(mktemp -t quark-pip-constraints.XXXXXX)
pip freeze | grep -E "^(torch|torchvision)==" > "${constraints_file}"
echo "Pinning torch + torchvision via pip constraints:"
cat "${constraints_file}"

# brevitas is installed with --no-deps because its setuptools<70.0 pin conflicts with newer
# torch's setuptools>=77.0.3; its other runtime deps are listed in test/requirements.txt.
# TODO: Remove explicit brevitas install, and add it back to `test/requirements.txt` once
# https://github.com/Xilinx/brevitas/pull/1563 is released.
pip install --no-deps brevitas
pip install -c "${constraints_file}" -r ./test/requirements.txt
pip install -c "${constraints_file}" "transformers==${transformers_version}"

echo "Installing built wheel: ${wheel_path}"
pip install -c "${constraints_file}" "${wheel_path}"

python -c "import quark; print(quark.__version__)"

pytest -m "not require_dual_gpu" \
    --ignore=test/test_for_cli \
    --tb=line --color=no \
    test/test_for_common test/test_for_onnx test/test_for_torch
