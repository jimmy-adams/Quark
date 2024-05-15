#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

model_name=(
            "llama-2-7b-chat" \
            "opt-6.7b" \
            "qwen1.5-0.5B" \
            )
model_dir=(
            "/group/modelzoo/sequence_learning/weights/nlp-pretrained-model/llama-2-7b-chat_pretrained_pytorch" \
            "/group/modelzoo/sequence_learning/weights/nlp-pretrained-model/opt_6.7b_pretrained_pytorch" \
            "Qwen/Qwen1.5-0.5B" \
            )
output_dir="output_dir"

sample_size=512
context_size=1024
patch_size=1  # If want to test all data in the dataset, please unset this variable.

echo "PPL eval for kv cache:"
echo "Parameters:"
echo "* sample size: $sample_size"
echo "* context_size: $context_size"
echo "* patch_size: $patch_size"
echo "* dataset: wikitext-2-raw-v1 test"

length=${#model_name[@]}
for ((i=0; i<${length}; i++)); do
    echo -e "========================================\n"
    echo "${model_name[$i]}"
    curr_model_dir=${model_dir[$i]}
    echo "Quantization: None, KV cache dtype: None"
    CUDA_VISIBLE_DEVICES=$1 python3 quantize_quark.py --model_dir $curr_model_dir \
                                                    --output_dir $output_dir \
                                                    --num_calib_data 128 \
                                                    --skip_quantization \
                                                    --use_ppl_eval_for_kv_cache \
                                                    --ppl_eval_for_kv_cache_context_size $context_size \
                                                    --ppl_eval_for_kv_cache_sample_size $sample_size \
                                                    --ppl_eval_for_kv_cache_patch_size $patch_size  # If want to test all data in the dataset, please delete this line of code.
    echo "--------------------"
    echo "Quantization: w_fp8_a_fp8, KV cache dtype: fp8"
    CUDA_VISIBLE_DEVICES=$1 python3 quantize_quark.py --model_dir $curr_model_dir \
                                                    --output_dir $output_dir \
                                                    --num_calib_data 128 \
                                                    --quant_scheme w_fp8_a_fp8 \
                                                    --kv_cache_dtype fp8 \
                                                    --use_ppl_eval_for_kv_cache \
                                                    --ppl_eval_for_kv_cache_context_size $context_size \
                                                    --ppl_eval_for_kv_cache_sample_size $sample_size \
                                                    --ppl_eval_for_kv_cache_patch_size $patch_size  # If want to test all data in the dataset, please delete this line of code.
    echo ""
done
