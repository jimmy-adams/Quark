#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
#!/bin/bash
#set -e

if [ -n "$WORKSPACE_ROOT_DIR" ]; then
    cd "${WORKSPACE_ROOT_DIR}/examples/torch/diffusers"
    log_dir="${WORKSPACE_ROOT_DIR}/logs_regression_test"
else
    SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
    cd "${SCRIPT_DIR}/../"
    log_dir="${SCRIPT_DIR}/../../../../logs_regression_test"
fi

# ------------------------------------------------
# Verify CUDA and essential Python packages
# ------------------------------------------------
python -c 'import torch; print("CUDA available:", torch.cuda.is_available())'
python -c 'import quark'
echo "HUGGINGFACE_HUB_CACHE: ${HUGGINGFACE_HUB_CACHE}"
echo "HF_DATASETS_CACHE: ${HF_DATASETS_CACHE}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"

if [ ! -d "$log_dir" ]; then
    mkdir -p "$log_dir"
else
    echo "Log directory already exists: $log_dir"
fi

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

# ------------------------------------------------
# Model and quantization configurations
# ------------------------------------------------
declare -a MODELS=(
    'stabilityai/stable-diffusion-xl-base-1.0'
    'runwayml/stable-diffusion-v1-5'
)

declare -a QCONFIGS=(
    "float"
    "w_int8_per_tensor_sym"
    "w_fp8_a_fp8"
    "w_int8_a_int8"
)

TOTAL_TIME=0

# ------------------------------------------------
# Function to run quantization and testing
# ------------------------------------------------
run_quantization() {
    local model_id="$1"
    local config="$2"
    local controlnet_id="$3"
    local qcfile="$4"

    local model_name="${model_id//\//_}"
    local controlnet_name="${controlnet_id//\//_}"
    local log_file="${log_dir}/diffusers_${model_name}_${config}.log"

    echo "==== Start $model_id | $config ====" | tee -a "$log_file"
    local start_time=$SECONDS

    if [[ "$config" == "float" ]]; then
        # Run test without quantization
        python quantize_diffusers.py \
            --model_id "$model_id" \
            --controlnet_id "$controlnet_id" \
            --skip_quantization \
            --export_path ./ \
            --test \
            --test_size 50 \
            --test_prompts "$test_image" 2>&1 | tee -a "$log_file"
    else
        # Calibration phase
        python quantize_diffusers.py \
            --model_id "$model_id" \
            --controlnet_id "$controlnet_id" \
            --quant_config_file_path "$qcfile" \
            --dump_data_folder coco2014_calib_data \
            --calib_prompts "$calib_image" \
            --export_path ./ \
            --export safetensor \
            --calib_size 50 2>&1 | tee -a "$log_file"

        # Test phase
        python quantize_diffusers.py \
            --model_id "$model_id" \
            --model_name unet \
            --controlnet_id "$controlnet_id" \
            --quant_config_file_path "$qcfile" \
            --load \
            --export_path ./ \
            --test \
            --test_size 50 \
            --test_prompts "$test_image" 2>&1 | tee -a "$log_file"
    fi

    # Calculate elapsed time
    local elapsed=$((SECONDS - start_time))
    date -ud "@$elapsed" "+Time elapsed: %H:%M:%S" | tee -a "$log_file"
    TOTAL_TIME=$((TOTAL_TIME + elapsed))
    echo "==== Done $model_id | $config ====" | tee -a "$log_file"
}

# ------------------------------------------------
# Loop through models and quantization configs
# ------------------------------------------------
for model_id in "${MODELS[@]}"; do
    if [[ "$model_id" == "runwayml/stable-diffusion-v1-5" ]]; then
        controlnet_id="lllyasviel/control_v11p_sd15_canny"
    else
        controlnet_id="diffusers/controlnet-canny-sdxl-1.0"
    fi

    for config in "${QCONFIGS[@]}"; do
        # Skip invalid combination
        if [[ "$config" == "w_int8_a_int8" && "$model_id" != "stabilityai/stable-diffusion-xl-base-1.0" ]]; then
            echo "Skip $model_id with $config (not applicable)"
            continue
        fi

        # Select quantization config file
        qcfile=""
        case "${model_id}_${config}" in
            "stabilityai/stable-diffusion-xl-base-1.0_w_int8_per_tensor_sym")
                qcfile="models/stabilityai/stable-diffusion-xl-base-1.0_w_int8_per_tensor_sym.json"
                ;;
            "stabilityai/stable-diffusion-xl-base-1.0_w_fp8_a_fp8")
                qcfile="models/stabilityai/stable-diffusion-xl-base-1.0_w_fp8_a_fp8.json"
                ;;
            "stabilityai/stable-diffusion-xl-base-1.0_w_int8_a_int8")
                qcfile="models/stabilityai/stable-diffusion-xl-base-1.0_unet.json"
                ;;
            "runwayml/stable-diffusion-v1-5_w_int8_per_tensor_sym")
                qcfile="models/runwayml/stable-diffusion-v1-5_w_int8_per_tensor_sym.json"
                ;;
            "runwayml/stable-diffusion-v1-5_w_fp8_a_fp8")
                qcfile="models/runwayml/stable-diffusion-v1-5_w_fp8_a_fp8.json"
                ;;
        esac

        if [[ -z "$qcfile" && "$config" != "float" ]]; then
            echo "Warning: missing qcfile for ${model_id}_${config}, skip"
            continue
        fi

        run_quantization "$model_id" "$config" "$controlnet_id" "$qcfile"
    done
done

# ------------------------------------------------
# Write total execution time
# ------------------------------------------------
date -ud "@$TOTAL_TIME" "+Total elapsed: %H:%M:%S" | tee "${log_dir}/diffusers_total_time.log"
