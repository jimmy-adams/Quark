#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
#!/bin/bash
# set -e

if [ -n "$WORKSPACE_ROOT_DIR" ]; then
    cd ${WORKSPACE_ROOT_DIR}/examples/torch/vision
    log_dir=${WORKSPACE_ROOT_DIR}/logs_regression_test
else
    SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
    cd ${SCRIPT_DIR}/../
    log_dir=${SCRIPT_DIR}/../../../../logs_regression_test
fi
if [ ! -n "$IMAGE_DATA_DIR" ]; then
    IMAGE_DATA_DIR="/group/modelzoo/test_dataset/Imagenet"
fi

if [ ! -d "$log_dir" ]; then
    mkdir -p "$log_dir"
fi

ResNet18_Weights_Url=https://download.pytorch.org/models/resnet18-f37072fd.pth
MobileNet_V2_Weights_Url=https://download.pytorch.org/models/mobilenet_v2-b0353104.pth

declare -A MODEL_WEIGHT=(
    ['resnet18']=$ResNet18_Weights_Url \
    ['mobilenetv2']=$MobileNet_V2_Weights_Url
)

# -----------------pre check ---------------------------------
#verify cuda
python -c 'import torch;assert torch.cuda.is_available()==True'
if [ $? -ne 0 ]; then
    echo "CUDA device is not avaliable!"
else
    echo "CUDA device is avaliable!"
fi
#verify quark
python -c 'import quark'
if [ $? -ne 0 ]; then
    echo "quark import failed!"
else
    echo "quark import successful!"
fi

pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/rocm6.2

TOTAL_TIME=0
echo "Regression Working Path: $(pwd)"

# ----------------------regression test---------------------
for key in "${!MODEL_WEIGHT[@]}"; do
    # ------------get url and check whether exist------------
    # URL
    url=${MODEL_WEIGHT[$key]}
    # File name
    filename=$(basename "$url")
    # Check exist?
    if [ -e $filename ]; then
        echo "Filealready exists."
    else
        echo "File does not exist. Then download"
        wget $url
    fi
    SECONDS=0
    # --------------------Quantization-----------------------
    model_name=$key
    pre_train_weight="./"$filename
    quant_rst=./quant_result
    # Run PTQ&QAT
    log_file="${log_dir}/${model_name}.log"
    cmd="python3 quantize.py --save_dir=$quant_rst --model_name=$model_name --pretrained=$pre_train_weight --data_dir=$IMAGE_DATA_DIR --qat --early_stop > ${log_file} 2>&1"
    echo "cmd"$cmd
    echo ${cmd} |tee ${log_file}
    eval ${cmd}
    date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}
    TOTAL_TIME=$((TOTAL_TIME+SECONDS))

    #------------------------After quantization------------------------
    # rm weight file and quantization outfile
    # rm $pre_train_weight
    # rm -rf $quant_rst
done
echo "${TOTAL_TIME}" |tee -a ${log_dir}/vision_total_time.log

pip install torch==2.3.0+rocm6.0 torchvision==0.18.0+rocm6.0 -f https://download.pytorch.org/whl/torch_stable.html
