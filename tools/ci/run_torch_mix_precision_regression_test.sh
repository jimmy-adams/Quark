#!/bin/bash
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

set -eo pipefail

# Runs the mix-precision search/eval regression inside the vLLM container.
#
# Unlike the other run_*_regression_test.sh scripts, this one deliberately does
# NOT call set_conda: mix_precision.py drives vLLM for evaluation, so it must run
# in the container's own Python environment (the vLLM image ships its torch /
# vLLM stack). We only (1) install Quark into that environment via the shared
# install_quark selector -- so this regression can exercise the published
# artifactory wheel (universal/native) or a pinned URL, not just a local source
# build -- and (2) pin transformers, then launch the search.

if [ "$#" -lt 8 ]; then
    echo "Usage: $0 <cfg_name> <model_name> <model_path> <tp> <python_version> <pytorch_version> <accelerator_version> <transformers_version>"
    echo "       (mix_precision CLI args are passed via the MIX_PRECISION_ARGS env var)"
    exit 1
fi

CFG_NAME="$1"
MODEL_NAME="$2"
MODEL_PATH="$3"
TP="$4"
PYTHON_VERSION="$5"
PYTORCH_VERSION="$6"
ACCELERATOR_VERSION="$7"
TRANSFORMERS_VERSION="$8"
# Passed via env (not a positional arg) because it contains embedded quotes,
# e.g. --exclude "lm_head" "*mlp.gate" -- forwarding it as an env var avoids
# mangling those quotes through the docker `bash -c` boundary.
MIX_PRECISION_ARGS="${MIX_PRECISION_ARGS:?MIX_PRECISION_ARGS env var must be set}"

LOG_DIR="${WORKSPACE_ROOT_DIR}/logs_mix_precision_${MODEL_NAME}_${CFG_NAME}"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/mix_precision_search.log"

source "${WORKSPACE_ROOT_DIR}/tools/ci/utils.sh"
# Sourcing install_quark.sh requires (python_version, workspace_root_dir,
# accelerator_version) and defines install_quark + the verify helpers. It does
# NOT touch conda unless set_conda is called explicitly (which we don't).
source "${WORKSPACE_ROOT_DIR}/tools/ci/install_quark.sh" "${PYTHON_VERSION}" "${WORKSPACE_ROOT_DIR}" "${ACCELERATOR_VERSION}"

# install_quark's native-variant selection falls back to these when the
# QUARK_WHEEL_* overrides are unset, so the wheel matches the container env.
export PYTHON_VERSION PYTORCH_VERSION ACCELERATOR_VERSION

# Install Quark per the QUARK_* env (wheel URL > artifactory package > source).
install_quark
verify_quark_basic_import

pip install "transformers==${TRANSFORMERS_VERSION}"

cd "${WORKSPACE_ROOT_DIR}/examples/torch/experimental/mix_precision"

CMD="python3 mix_precision.py --model_dir ${MODEL_PATH} -tp ${TP} ${MIX_PRECISION_ARGS}"
echo ">>> Running mix_precision search: ${CMD}"
SECONDS=0
eval "${CMD}" 2>&1 | tee "${LOG_FILE}"
duration=$SECONDS
date -ud "@$duration" "+Time elapsed: %H:%M:%S" | tee -a "${LOG_FILE}"

# --- CI regression gate (C+E) ---------------------------------------------
# mix_precision.py always exits 0 even when the search errors out or finds no
# valid config (it must not be modified here), so derive pass/fail from its log.
#   C: a candidate errored          -> log line "Error evaluating config ..."
#   E: nothing passed the threshold -> no "valid: True" log line
gate_failed=0
if grep -q "Error evaluating config" "${LOG_FILE}"; then
    echo "[CI-GATE][FAIL] A candidate config errored during evaluation."
    gate_failed=1
fi
if ! grep -q "valid: True" "${LOG_FILE}"; then
    echo "[CI-GATE][FAIL] No candidate config passed --eval_threshold."
    gate_failed=1
fi
if [ "${gate_failed}" -ne 0 ]; then
    echo "Mix precision regression FAILED the CI gate."
    exit 1
fi

echo "Mix precision regression finished."
