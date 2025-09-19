#!/bin/bash

#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

set -x

if [ ! -n "$Calibration_DATA_DIR" ]; then
    Calibration_DATA_DIR="/group/ossmodelzoo/quark_onnx/imagenet/data/calib_1000"
fi
if [ ! -n "$Validation_DATA_DIR" ]; then
    Validation_DATA_DIR="/group/modelzoo/test_dataset/Imagenet/val"
fi
if [ -n "$WORKSPACE_ROOT_DIR" ]; then
    log_dir=${WORKSPACE_ROOT_DIR}/logs_regression_test
else
    SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
    log_dir=${SCRIPT_DIR}/../../../logs_regression_test
fi
if [ ! -d "$log_dir" ]; then
    mkdir -p "$log_dir"
fi
cd ../accuracy_improvement/mixed_precision/
python -m pip install -r ../utils/requirements.txt

if [ ! -d "models" ]; then
    mkdir models && python ../utils/export_onnx.py densenet121.ra_in1k
fi

python quantize_model.py \
    --model_name densenet121.ra_in1k \
    --input_model_path models/densenet121.ra_in1k.onnx \
    --output_model_path models/densenet121.ra_in1k_mixed_precision_quantized.onnx \
    --calibration_dataset_path $Calibration_DATA_DIR \
    --config S16S16_MIXED_S8S8 \
    > ${log_dir}/mixed_precision_densenet121.ra_in1k_quant_S16S16_MIXED_S8S8.log 2>&1

python ../utils/onnx_validate.py \
    $Validation_DATA_DIR \
    --model-name densenet121.ra_in1k \
    --batch-size 1 \
    --onnx-input models/densenet121.ra_in1k_mixed_precision_quantized.onnx \
    > ${log_dir}/mixed_precision_densenet121.ra_in1k_validate_S16S16_MIXED_S8S8.log 2>&1

python -m pip uninstall -yr ../utils/requirements.txt
cd ../../internal_scripts/
