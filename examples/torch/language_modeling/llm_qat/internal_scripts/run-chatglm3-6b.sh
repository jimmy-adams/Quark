#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
#!/bin/bash
# set -e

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

if [[ $(echo "$TORCH_VERSION >= 2.4.0" | bc -l) -ne 1 ]]; then
    echo "Current torch version is $TORCH_VERSION, run script need at least torch 2.4 , installing..."
    pip uninstall -y torchvision torch
    pip install 'torch==2.4.0+rocm6.0' --extra-index-url https://download.pytorch.org/whl/rocm6.0
    conda list torch
fi

pip install -r requirements.txt
# for evaluate steps
pip install -r ../llm_eval/requirements.txt
pip install pillow
# chatglm 4.44.0
pip install 'transformers==4.44.0'
# phi35 4.43.2
#pip install 'transformers==4.43.2'

if [ -n "$PRETRAINED_MODEL_DIR" ]; then
    declare -A MODEL_DATAPATH=(
    ['Phi-3.5-mini-instruct']="${PRETRAINED_MODEL_DIR}/microsoft/Phi-3.5-mini-instruct"
    ['THUDM_chatglm3_6b']="${PRETRAINED_MODEL_DIR}/THUDM/chatglm3-6b"
    )
else
    # config the modeldirs in oss env.
    PRETRAINED_MODEL_DIR="/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/"
    declare -A MODEL_DATAPATH=(
    ['Phi-3.5-mini-instruct']="${PRETRAINED_MODEL_DIR}/microsoft/Phi-3.5-mini-instruct"
    ['THUDM_chatglm3_6b']="${PRETRAINED_MODEL_DIR}/THUDM/chatglm3-6b"
    )
fi

TOTAL_TIME=0
echo "pwd -> $(pwd)"

model_name='THUDM_chatglm3_6b'
MODEL_DIR=${MODEL_DATAPATH[${model_name}]}
QUANT_SCHEME="w_uint4_asym"
finetune_checkpoint="./finetune_checkpoint/Chatglm3-6B"
mkdir -p $finetune_checkpoint

# step1
# for accelerate:
# '--eval_task mmlu_management'
# default:
# '--eval_task openllm'
SECONDS=0
log_file=${log_dir}/llm_qat_${model_name}_test_bf16.log
CUDA_VISIBLE_DEVICES=5 python main.py \
                     --model ${MODEL_DIR} \
                     --model_trust_remote_code \
                     --skip_quantization \
                     --skip_finetune \
                     --eval_task openllm 2>&1| tee ${log_file}
date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}
TOTAL_TIME=$((TOTAL_TIME+SECONDS))


#output_dir="./quantized_model/phi35"
# for accelerate:
# --finetune_epoch 1 \
# --finetune_iter 5 \
# for default:
# --finetune_iter 500 \
# --finetune_epoch 10 \

SECONDS=0
log_file=${log_dir}/llm_qat_${model_name}_finetune_${QUANT_SCHEME}.log
output_dir="./quantized_model/chatglm"
CUDA_VISIBLE_DEVICES=4,5,6,7 python main.py \
                     --model ${MODEL_DIR} \
                     --model_trust_remote_code \
                     --quant_scheme ${QUANT_SCHEME} \
                     --group_size 128 \
                     --finetune_dataset wikitext \
                     --finetune_datasubset wikitext-2-raw-v1 \
                     --finetune_epoch 10 \
                     --finetune_lr 2e-5 \
                     --finetune_iter 500 \
                     --finetune_seqlen 512 \
                     --finetune_batchsize 8 \
                     --finetune_checkpoint $finetune_checkpoint \
                     --model_export hf_format \
                     --output_dir $output_dir \
                     --skip_evaluation 2>&1| tee $log_file
date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}
TOTAL_TIME=$((TOTAL_TIME+SECONDS))

# step3
# for accelerate:
# '--eval_task mmlu_management'
# default:
# '--eval_task openllm'
SECONDS=0
log_file=${log_dir}/llm_qat_${model_name}_test_${QUANT_SCHEME}_finetuned.log
CUDA_VISIBLE_DEVICES=5 python main.py \
                        --model ${MODEL_DIR} \
                        --model_trust_remote_code \
                        --skip_finetune \
                        --model_reload \
                        --import_model_dir $output_dir \
                        --eval_task openllm 2>&1| tee $log_file
date -ud "@$SECONDS" "+Time elapsed: %H:%M:%S" |tee -a ${log_file}
TOTAL_TIME=$((TOTAL_TIME+SECONDS))


echo 'Recovery env for torch'
pip uninstall -y torch
pip install 'torch==2.3.0+rocm6.0' 'torchvision==0.18.0+rocm6.0' --extra-index-url https://download.pytorch.org/whl/rocm6.0
conda list torch

date -ud @${TOTAL_TIME} "+Time elapsed: %H:%M:%S" |tee -a ${log_dir}/llm_qat_${model_name}_total_time.log
