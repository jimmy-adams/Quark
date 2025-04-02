#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
#!/bin/bash
# set -e

if [ -n "$WORKSPACE_ROOT_DIR" ]; then
    cd ${WORKSPACE_ROOT_DIR}/examples/torch/language_modeling
    log_dir=${WORKSPACE_ROOT_DIR}/logs_regression_test
else
    SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
    cd ${SCRIPT_DIR}/../
    log_dir=${SCRIPT_DIR}/../../../../logs_regression_test
fi

ResNet18_Weights_Url=https://download.pytorch.org/models/resnet18-f37072fd.pth
MobileNet_V2_Weights_Url=https://download.pytorch.org/models/mobilenet_v2-b0353104.pth

declare -A MODEL_WEIGHT=(
    ['resnet18']=$ResNet18_Weights_Url \
    ['mobilenetv2']=$MobileNet_V2_Weights_Url
)


for key in "${!MODEL_WEIGHT[@]}"; do
    # --------------------run analysis-----------------------
    model_name=$key
    log_file="${log_dir}/${model_name}.log"
    PTQ_result=$(cat $log_file | grep "* Acc@1" | head -n 1)
    QAT_result=$(cat $log_file | grep "* Acc@1" | sort | tail -n 1)
    echo "${model_name}'s PTQ_result:""$PTQ_result"
    echo "${model_name}'s QAT result:""$QAT_result"

done
