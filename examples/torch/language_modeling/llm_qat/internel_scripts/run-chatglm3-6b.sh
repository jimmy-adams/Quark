#!/bin/bash

QUANT_SCHEME="w_uint4_g128_asym"
MODEL_DIR="/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/THUDM/chatglm3-6b/"
FINETUNE_DATA=wikitext
FINETUNE_DATASET=wikitext-2-raw-v1
#FINETUNE_DATA=shibing624/AdvertiseGen
#FINETUNE_DATASET=default
EPOCH=10
LR=2e-5
ITER=500
SEQLEN=512
BATCHSIZE=8

OUTPUT_DIR=./Chatglm3-6B-EPOCH-${EPOCH}-LR-${LR}-ITER-${ITER}-SEQLEN-${SEQLEN}-BATCHSIZE-${BATCHSIZE}

if [ ! -d ${OUTPUT_DIR} ];then
  mkdir ${OUTPUT_DIR}
  echo ${OUTPUT_DIR}
fi

ACTION=$1

if [[ ${ACTION} == "ORIGIN" ]]; then
    LOG_FILE=test_bf16.log
    CUDA_VISIBLE_DEVICES=0 python main.py \
                         --model ${MODEL_DIR} \
                         --model_trust_remote_code \
                         --output_dir ${OUTPUT_DIR} \
                         --skip_quantization \
                         --skip_finetune \
                         --eval_task wikitext | tee ${OUTPUT_DIR}/${LOG_FILE}

    CUDA_VISIBLE_DEVICES=0 python main.py \
                         --model ${MODEL_DIR} \
                         --model_trust_remote_code \
                         --output_dir ${OUTPUT_DIR} \
                         --skip_quantization \
                         --skip_finetune \
                         --eval_task openllm \
                         --eval_batch_size 2 | tee -a ${OUTPUT_DIR}/${LOG_FILE}

elif [[ ${ACTION} == "QUANT" ]]; then
    LOG_FILE=test_${QUANT_SCHEME}.log
    CUDA_VISIBLE_DEVICES=1 python main.py \
                         --model ${MODEL_DIR} \
                         --model_trust_remote_code \
                         --output_dir ${OUTPUT_DIR} \
                         --quant_scheme ${QUANT_SCHEME} \
                         --skip_finetune \
                         --eval_task wikitext | tee ${OUTPUT_DIR}/${LOG_FILE}

    CUDA_VISIBLE_DEVICES=1 python main.py \
                         --model ${MODEL_DIR} \
                         --model_trust_remote_code \
                         --output_dir ${OUTPUT_DIR} \
                         --quant_scheme ${QUANT_SCHEME} \
                         --skip_finetune \
                         --eval_task openllm \
                         --eval_batch_size 2 | tee -a ${OUTPUT_DIR}/${LOG_FILE}

elif [[ ${ACTION} == "FINETUNE" ]]; then
    LOG_FILE=finetune_${QUANT_SCHEME}.log
    CUDA_VISIBLE_DEVICES=4,5,6,7 python main.py \
                         --model ${MODEL_DIR} \
                         --model_trust_remote_code \
                         --output_dir ${OUTPUT_DIR} \
                         --quant_scheme ${QUANT_SCHEME} \
                         --finetune_dataset ${FINETUNE_DATA} \
                         --finetune_datasubset ${FINETUNE_DATASET} \
                         --finetune_epoch ${EPOCH} \
                         --finetune_lr ${LR} \
                         --finetune_iter ${ITER} \
                         --finetune_seqlen ${SEQLEN} \
                         --finetune_batchsize ${BATCHSIZE} \
                         --skip_evaluation | tee ${OUTPUT_DIR}/${LOG_FILE}

    LOG_FILE=test_${QUANT_SCHEME}_finetuned.log
    CUDA_VISIBLE_DEVICES=4 python main.py \
                         --model ${MODEL_DIR} \
                         --model_trust_remote_code \
                         --output_dir ${OUTPUT_DIR} \
                         --quant_scheme ${QUANT_SCHEME} \
                         --quant_resume \
                         --skip_finetune \
                         --eval_task wikitext | tee ${OUTPUT_DIR}/${LOG_FILE}

    CUDA_VISIBLE_DEVICES=4 python main.py \
                         --model ${MODEL_DIR} \
                         --model_trust_remote_code \
                         --output_dir ${OUTPUT_DIR} \
                         --quant_scheme ${QUANT_SCHEME} \
                         --quant_resume \
                         --skip_finetune \
                         --eval_task openllm \
                         --eval_batch_size 2 | tee -a ${OUTPUT_DIR}/${LOG_FILE}
else
    echo "
    Need Specify Action
    RUN: bash run-chatglm.sh ORIGIN or run-chatglm.sh QUANT or bash run-chatglm.sh FINETUNE
    "
fi
