#!/bin/bash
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

cd ../accuracy_improvement/layerwise_percentile/
python -m pip install -r ../utils/requirements.txt

if [ ! -d "models" ]; then
    mkdir models && python ../utils/export_onnx.py resnet152
fi

python quantize_model.py \
    --model_name resnet152 \
    --input_model_path models/resnet152.onnx \
    --output_model_path models/resnet152_layerwise_percentile.onnx \
    --config S8S8_AAWS \
    --calib_method layerwise_percentile \
    --calibration_dataset_path $Calibration_DATA_DIR \
    > ${log_dir}/layerwise_percentile_resnet152_quant_S8S8_AAWS.log 2>&1

python ../utils/onnx_validate.py \
    $Validation_DATA_DIR \
    --model-name resnet152 \
    --batch-size 1 \
    --onnx-input models/resnet152_layerwise_percentile.onnx \
    > ${log_dir}/layerwise_percentile_resnet152_validate_S8S8_AAWS.log 2>&1

python -m pip uninstall -yr ../utils/requirements.txt

cd ../../internal_scripts/
