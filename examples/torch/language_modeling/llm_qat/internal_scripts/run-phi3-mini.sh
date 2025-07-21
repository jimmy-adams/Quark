#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
#!/bin/bash
# set -e

IFS=',' read -r -a devices <<< "$CUDA_VISIBLE_DEVICES"

gpu1=${devices[0]:-}
gpu2=${devices[1]:-}
gpu3=${devices[2]:-}
gpu4=${devices[3]:-}

if [[ -z "$gpu1" || -z "$gpu2" || -z "$gpu3" || -z "$gpu4" ]]; then
  echo "Error: test need 4 card for finetune and 1 card for other test on MI210 or MI250, but CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES not fit"
  exit 1
fi

echo "gpu1=$gpu1"
echo "gpu2=$gpu2"
echo "gpu3=$gpu3"
echo "gpu4=$gpu4"

if [ -n "$WORKSPACE_ROOT_DIR" ]; then
    cd ${WORKSPACE_ROOT_DIR}/examples/torch/language_modeling/llm_qat
    log_dir=${WORKSPACE_ROOT_DIR}/logs_regression_test
else
    SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
    cd ${SCRIPT_DIR}/../
    log_dir=${SCRIPT_DIR}/../../../../../logs_regression_test
fi
mkdir -p $log_dir

# torch in rocm
TORCH_VERSION=$(python -c "import torch; print(torch.__version__.split('+')[0])")

python - <<EOF
from packaging import version
import sys

torch_version = version.parse("$TORCH_VERSION")
required_version = version.parse("2.6.0")

if torch_version < required_version:
    print(f"Current torch version is {torch_version}, run script need at least torch 2.6, installing...")
    sys.exit(1)
EOF

if [ $? -eq 1 ]; then
    pip uninstall -y torchvision torch
    pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/rocm6.1
    conda list torch
else
    echo "No need to install torch 2.6.0"
fi

# for evaluate steps
pip install -r ../llm_eval/requirements.txt
pip install -r requirements.txt
pip install pillow

if [ -n "$PRETRAINED_MODEL_DIR" ]; then
    declare -A MODEL_DATAPATH=(
    ['Phi-3.5-mini-instruct']="${PRETRAINED_MODEL_DIR}/microsoft/Phi-3.5-mini-instruct"
    ['THUDM_chatglm3_6b']="${PRETRAINED_MODEL_DIR}/THUDM/chatglm3-6b"
    )
else
    # config the modeldirs in oss env.
    PRETRAINED_MODEL_DIR="/group/ossmodelzoo/quark_torch/huggingface_pretrained_models"
    declare -A MODEL_DATAPATH=(
    ['Phi-3.5-mini-instruct']="${PRETRAINED_MODEL_DIR}/microsoft/Phi-3.5-mini-instruct"
    ['THUDM_chatglm3_6b']="${PRETRAINED_MODEL_DIR}/THUDM/chatglm3-6b"
    )
fi

TOTAL_TIME=0
echo "pwd -> $(pwd)"

model_name='Phi-3.5-mini-instruct'
MODEL_DIR=${MODEL_DATAPATH[${model_name}]}
finetune_checkpoint="./finetune_checkpoint/Phi-3-mini"
mkdir -p $finetune_checkpoint

# step1: eval non-quantized model
EVAL_TASK=mmlu_management
EVAL_OUTPUT_PATH=./${model_name}_${EVAL_TASK//,/_}_non_quantized_eval_results
SECONDS=0
EVAL_BATCH=4
log_file=${log_dir}/llm_qat_${model_name}_test_bf16.log
export CUDA_VISIBLE_DEVICES=${gpu1}
python main.py \
        --model ${MODEL_DIR} \
        --output_dir $finetune_checkpoint \
        --skip_quantization \
        --skip_finetune \
        --eval_result_output_path ${EVAL_OUTPUT_PATH} \
        --per_device_eval_batch_size ${EVAL_BATCH} \
        --attn_implementation "sdpa" \
        --eval_task ${EVAL_TASK} 2>&1| tee ${log_file}
date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}
TOTAL_TIME=$((TOTAL_TIME+SECONDS))


# step 2: QAT Training
SECONDS=0
log_file=${log_dir}/llm_qat_${model_name}_finetune.log
output_dir="./quantized_model/Phi-3-mini"
rm -rf "$output_dir"

NUM_GPUS=4
BATCH_SIZE_PER_GPU=2
TOTAL_BATCH_SIZE=32
GRADIENT_ACC_STEPS=$(($TOTAL_BATCH_SIZE/$NUM_GPUS/$BATCH_SIZE_PER_GPU))

FSDP_CONFIG=./fsdp_configs/phi3_fsdp_config.json
NUM_EPOCHS=5
LR=2e-5
MAX_SEQ_LEN=512

CUDA_VISIBLE_DEVICES=${gpu1},${gpu2},${gpu3},${gpu4} accelerate launch --num_processes=${NUM_GPUS} main.py \
                     --fsdp "full_shard auto_wrap" \
                     --fsdp_config ${FSDP_CONFIG} \
                     --model ${MODEL_DIR} \
                     --model_trust_remote_code \
                     --quant_scheme w_uint4_asym \
                     --group_size 128 \
                     --finetune_dataset wikitext \
                     --num_train_epochs ${NUM_EPOCHS} \
                     --learning_rate ${LR} \
                     --finetune_seqlen ${MAX_SEQ_LEN} \
                     --per_device_train_batch_size ${BATCH_SIZE_PER_GPU} \
                     --per_device_eval_batch_size ${BATCH_SIZE_PER_GPU} \
                     --model_export hf_format \
                     --output_dir $finetune_checkpoint \
                     --model_export_dir ${output_dir} \
                     --gradient_accumulation_steps ${GRADIENT_ACC_STEPS} \
                     --skip_evaluation 2>&1| tee $log_file
date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" | tee -a ${log_file}
TOTAL_TIME=$((TOTAL_TIME+SECONDS))

# step3: eval quantized model
SECONDS=0
log_file=${log_dir}/llm_qat_${model_name}_test_finetuned.log
EVAL_BATCH=4
export CUDA_VISIBLE_DEVICES=${gpu1}
EVAL_TASK=mmlu_management
EVAL_OUTPUT_PATH=./${model_name}_${EVAL_TASK//,/_}_quantized_eval_results
python main.py \
        --model ${MODEL_DIR} \
        --output_dir $finetune_checkpoint \
        --skip_finetune \
        --model_reload \
        --import_model_dir $output_dir \
        --eval_result_output_path ${EVAL_OUTPUT_PATH} \
        --per_device_eval_batch_size ${EVAL_BATCH} \
        --attn_implementation "sdpa" \
        --eval_task ${EVAL_TASK} 2>&1| tee $log_file
date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" | tee -a ${log_file}
TOTAL_TIME=$((TOTAL_TIME+SECONDS))

# cleaning dirs and files
rm -fr ./finetune_checkpoint/ ./quantized_model/ ./THUDM_chatglm3_6b_*_quantized_eval_results/

echo 'Recovery env for torch'
pip uninstall -y torch
pip install 'torch==2.5.1+rocm6.2' 'torchvision==0.20.1+rocm6.2' --extra-index-url https://download.pytorch.org/whl/
conda list torch

date -ud @${TOTAL_TIME} "+Time elapsed: %H:%M:%S" | tee -a ${log_dir}/llm_qat_${model_name}_total_time.log
