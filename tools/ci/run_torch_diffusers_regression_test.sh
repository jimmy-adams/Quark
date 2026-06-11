#!/bin/bash
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

set -eo pipefail

if [ "$#" -lt 9 ]; then
    echo "Usage: $0 <model_name> <controlnet_id> <config> <qcfile> [python_version] [onnxruntime_version] [pytorch_version] [accelerator_version] [transformers_version]"
    exit 1
fi

MODEL_NAME="$1"
CONTROLNET_ID="$2"
CONFIG="$3"
QCFILE="$4"
PYTHON_VERSION="$5"
ONNXRUNTIME_VERSION="$6"
PYTORCH_VERSION="$7"
ACCELERATOR_VERSION="$8"
TRANSFORMERS_VERSION="$9"
PATH_OR_URL_TO_QUARK_WHEEL=${10:-"${QUARK_WHEEL_PATH_OR_URL:-}"}


LOG_DIR="${WORKSPACE_ROOT_DIR}/logs_regression_test"
mkdir -p "$LOG_DIR"

source ${WORKSPACE_ROOT_DIR}/tools/ci/utils.sh
source ${WORKSPACE_ROOT_DIR}/tools/ci/install_quark.sh ${PYTHON_VERSION} ${WORKSPACE_ROOT_DIR} ${ACCELERATOR_VERSION}
conda_env_name="quark-env"

if [ "$GITHUB_ACTIONS" = "True" ]; then
    echo "Running on GitHub Actions"
    # Define the minimum and maximum sleep duration in seconds
    MIN_SLEEP=10
    MAX_SLEEP=600

    # Generate a random number within the desired range
    # (RANDOM % (MAX - MIN + 1)) + MIN
    RANDOM_SLEEP=$(( ( RANDOM % (MAX_SLEEP - MIN_SLEEP + 1) ) + MIN_SLEEP ))

    echo "Sleeping for $RANDOM_SLEEP seconds..."
    sleep "$RANDOM_SLEEP"
    echo "Awake!"
else
    echo "Not running on GitHub Actions"
fi

set_conda ${PYTHON_VERSION} ${conda_env_name} ${WORKSPACE_ROOT_DIR} ${ONNXRUNTIME_VERSION} ${PYTORCH_VERSION} ${ACCELERATOR_VERSION} ${TRANSFORMERS_VERSION} "activate"
install_quark

verify_quark_basic_import
clean_quark_torch_extensions_cache
# Need to precompile torch cpp ext to enable parallel testing
# Otherwise, parallel builds torch cpp ext. for each test would fail as they use the same Quark folder
verify_quark_import_with_kernel_build

# TODO: Use conda setup similar to tools/ci/unit_test.sh

cd "${WORKSPACE_ROOT_DIR}/examples/torch/diffusers"
pip install -q -r requirements.txt || { echo "pip install failed"; exit 1; }
export DIFFUSERS_ROOT="$PWD"
git clone https://github.com/mlcommons/inference.git
cd inference
git checkout 87ba8cb8a6a4f6525f26255fa513d902b17ab060
cd ./text_to_image/tools/
sh ./download-coco-2014.sh --num-workers 5
sh ./download-coco-2014-calibration.sh -n 5

cd "${DIFFUSERS_ROOT}"
export PYTHONPATH="${DIFFUSERS_ROOT}/inference/text_to_image/:$PYTHONPATH"
echo "PYTHONPATH -> $PYTHONPATH"

# Define dataset paths
calib_image="${DIFFUSERS_ROOT}/inference/text_to_image/coco2014/calibration/captions.tsv"
test_image="${DIFFUSERS_ROOT}/inference/text_to_image/coco2014/captions/captions_source.tsv"

SECONDS=0
NEW_MODEL_NAME="${MODEL_NAME//\//_}"
LOG_FILE="${LOG_DIR}/diffusers_${NEW_MODEL_NAME}_${CONFIG}.log"

# The 4th positional argument now carries the quant scheme (e.g.
# w_int8_per_tensor_sym, w_fp8_a_fp8). It is empty/ignored for the float
# baseline. Quantization and calibration go through get_calib_dataloader
# inside quantize_diffusers.py -- no JSON config files or dumped data.
QUANT_SCHEME="$QCFILE"

CONTROLNET_ARGS=""
if [[ -n "$CONTROLNET_ID" && "$CONTROLNET_ID" != "None" ]]; then
    # The conditioning image defaults to the HF test image baked into
    # quantize_diffusers.py (--input_image), matching the previous behavior.
    CONTROLNET_ARGS="--controlnet_id $CONTROLNET_ID"
fi

if [[ "$CONFIG" == "float" ]]; then
    # fp16 baseline (no quantization).
    python quantize_diffusers.py \
        --model_id "$MODEL_NAME" \
        $CONTROLNET_ARGS \
        --skip_quantization \
        --test \
        --test_size 50 \
        --test_prompts "$test_image" 2>&1 | tee -a "$LOG_FILE"
else
    # Quantize via get_calib_dataloader, export safetensors, then evaluate.
    python quantize_diffusers.py \
        --model_id "$MODEL_NAME" \
        $CONTROLNET_ARGS \
        --quant_scheme "$QUANT_SCHEME" \
        --calib_prompts "$calib_image" \
        --calib_size 50 \
        --export safetensor \
        --export_path ./quantized_models \
        --test \
        --test_prompts "$test_image" \
        --test_size 50 2>&1 | tee -a "$LOG_FILE"
fi


# Calculate elapsed time
duration=$SECONDS
date -ud "@$duration" "+Time elapsed: %H:%M:%S" | tee -a "$LOG_FILE"
