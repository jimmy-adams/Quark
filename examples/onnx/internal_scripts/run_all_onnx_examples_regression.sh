#!/bin/bash

#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

set -x

if [ -n "$WORKSPACE_ROOT_DIR" ]; then
    log_dir=${WORKSPACE_ROOT_DIR}/logs_regression_test
else
    SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
    log_dir=${SCRIPT_DIR}/../../../logs_regression_test
fi
if [ ! -n "$IMAGE_DATA_DIR" ]; then
    Calibration_DATA_DIR="/group/ossmodelzoo/quark_onnx/imagenet/data/calib_1000"
    Validation_DATA_DIR="/group/modelzoo/test_dataset/Imagenet/val"
else
    # Calibration_DATA_DIR="${IMAGE_DATA_DIR}/calib_1000"
    # Validation_DATA_DIR="${IMAGE_DATA_DIR}/val"
    Calibration_DATA_DIR="${IMAGE_DATA_DIR}/calib_200"
    Validation_DATA_DIR="${IMAGE_DATA_DIR}/calib_1000"
fi

if [ ! -d "$log_dir" ]; then
    mkdir -p "$log_dir"
fi


MAX_EXECUTION_TIME=$((3600 * 6))
onnx_example_scripts=("test_image_classification.sh" "test_accuracy_improvement_cle.sh"
                      "test_accuracy_improvement_adaround.sh" "test_accuracy_improvement_adaquant.sh"
                      "test_accuracy_improvement_mixed_precision.sh" "test_accuracy_improvement_layerwise_percentile.sh")

for script in "${onnx_example_scripts[@]}"; do
    echo "Starting $script ..."

    if ! Calibration_DATA_DIR=$Calibration_DATA_DIR Validation_DATA_DIR=$Validation_DATA_DIR log_dir=$log_dir timeout $MAX_EXECUTION_TIME ./$script; then
        echo "Execution of $script failed due to timeout. Please investigate the issue."
    else
        echo "$script ran successfully."
    fi

    echo "--------------------------------------"
done
