#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

CUDA_VISIBLE_DEVICES=4,5,6,7 python quantize_quark.py  \
                    --multi_gpu \
                    --model_dir /group/ossmodelzoo/quark_torch/huggingface_pretrained_models/THUDM/chatglm3-6b/ \
                    --data_type bfloat16 \
                    --quant_scheme w_int4_per_group_sym \
                    --finetune
