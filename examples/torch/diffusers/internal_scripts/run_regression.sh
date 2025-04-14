#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
#!/bin/bash
#set -e

if [ -n "$WORKSPACE_ROOT_DIR" ]; then
    cd ${WORKSPACE_ROOT_DIR}/examples/torch/diffusers
    log_dir=${WORKSPACE_ROOT_DIR}/logs_regression_test
else
    SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
    cd ${SCRIPT_DIR}/../
    log_dir=${SCRIPT_DIR}/../../../../logs_regression_test
fi

#verify cuda and quark
python -c 'import torch;print(torch.cuda.is_available())'
python -c 'import quark'
echo "HUGGINGFACE_HUB_CACHE in $0 is: ${HUGGINGFACE_HUB_CACHE}"
echo "HF_DATASETS_CACHE in $0 is: $HF_DATASETS_CACHE"
echo "CUDA_VISIBLE_DEVICES in $0 is: ${CUDA_VISIBLE_DEVICES}"

if [ ! -d "$log_dir" ]; then
    mkdir -p "$log_dir"
else
    echo "$log_dir dir exist."
fi

SECONDS=0
# download and set
pip install -q -r requirements.txt
if [[ $? != 0 ]];then
    echo "pip install failed"; exit 1
fi

export DIFFUSERS_ROOT=$PWD
git clone https://github.com/mlcommons/inference.git
cd inference
git checkout 87ba8cb8a6a4f6525f26255fa513d902b17ab060
cd ./text_to_image/tools/
sh ./download-coco-2014.sh --num-workers 5
sh ./download-coco-2014-calibration.sh -n 5
cd ${DIFFUSERS_ROOT}
export PYTHONPATH="${DIFFUSERS_ROOT}/inference/text_to_image/:$PYTHONPATH"
echo "PYTHONPATH -> $PYTHONPATH"

# calib&test
model_id="stabilityai/stable-diffusion-xl-base-1.0"
controlnet_id="diffusers/controlnet-canny-sdxl-1.0"
calib_image="${DIFFUSERS_ROOT}/inference/text_to_image/coco2014/calibration/captions.tsv"
test_image="${DIFFUSERS_ROOT}/inference/text_to_image/coco2014/captions/captions_source.tsv"

# sd1.0 w_fp8_a_fp8 start
config="w_fp8_a_fp8"
log_file=${log_dir}/diffusers_sd_v1.0#${config}.log
echo "log_file -> $log_file"
# calib
python quantize_diffusers.py \
  --model_id ${model_id} \
  --controlnet_id ${controlnet_id} \
  --quant_config_file_path models/stabilityai/stable-diffusion-xl-base-1.0_w_fp8_a_fp8.json \
  --dump_data_folder coco2014_calib_data \
  --calib_prompts ${calib_image} \
  --export safetensor \
  --export_path ./ \
  --calib_size 50 2>&1 |tee -a $log_file

# test
python quantize_diffusers.py \
  --model_id ${model_id} \
  --quant_config_file_path models/stabilityai/stable-diffusion-xl-base-1.0_w_fp8_a_fp8.json \
  --load \
  --model_name unet \
  --export_path ./ \
  --test \
  --test_size 50 \
  --test_prompts $test_image \
  --save_images_dir save_images/sdxl 2>&1 |tee -a $log_file
# sd1.0 w_fp8_a_fp8 end

# sd1.0 w_int8_a_int8 start
config="w_int8_a_int8"
log_file=${log_dir}/diffusers_sd_v1.0#${config}.log
echo "log_file -> $log_file"

# calib
python quantize_diffusers.py \
  --model_id ${model_id} \
  --controlnet_id ${controlnet_id} \
  --quant_config_file_path models/stabilityai/stable-diffusion-xl-base-1.0_unet.json \
  --dump_data_folder coco2014_calib_data \
  --calib_prompts ${calib_image} \
  --export safetensor \
  --export_path ./ \
  --calib_size 50 2>&1 |tee -a $log_file
# test
python quantize_diffusers.py \
  --model_id ${model_id} \
  --quant_config_file_path models/stabilityai/stable-diffusion-xl-base-1.0_unet.json \
  --load \
  --model_name unet \
  --export_path ./ \
  --test \
  --test_size 50 \
  --test_prompts $test_image \
  --save_images_dir save_images/sdxl_unet 2>&1 |tee -a $log_file
# sd1.0 w_int8_a_int8 end

# result data in coco_test_result.txt
date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee ${log_dir}/diffusers_total_time.log
