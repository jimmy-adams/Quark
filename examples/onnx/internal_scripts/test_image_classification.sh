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
cd ../image_classification/

python -m pip install -r requirements.txt

if [ ! -d "models" ]; then
    wget -P models https://github.com/onnx/models/raw/new-models/vision/classification/resnet/model/resnet50-v1-12.onnx
fi

python quantize_model.py \
    --input_model_path models/resnet50-v1-12.onnx \
    --output_model_path models/resnet50-v1-12_quantized.onnx \
    --calibration_dataset_path $Calibration_DATA_DIR \
    > ${log_dir}/image_classification_resnet50_quant.log 2>&1

python onnx_validate.py \
    $Validation_DATA_DIR \
    --batch-size 100 \
    --onnx-input models/resnet50-v1-12_quantized.onnx \
    > ${log_dir}/image_classification_resnet50_validate.log 2>&1

python -m pip uninstall -yr requirements.txt
cd ..
