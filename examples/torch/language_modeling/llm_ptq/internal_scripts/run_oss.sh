#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

set -e
export CUDA_VISIBLE_DEVICES=4

export MODEL_DIR=facebook/opt-125m
# TODO (meng): Use HF_HOME instead of /group/...
#              The path should be /group/amdneuralopt/huggingface/... instead of /group/ossmodelzoo/... or /group/ossdphi_algo_scratch_06/...
# export MODEL_DIR=facebook/opt-1.3b
# export MODEL_DIR=facebook/opt-6.7b
# export MODEL_DIR=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/meta-llama/Llama-2-7b-hf
# export MODEL_DIR=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/meta-llama/Llama-2-13b-hf
# export MODEL_DIR=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/meta-llama/Meta-Llama-3.1-8B
# export MODEL_DIR=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/Meta-Llama-3.2-11B-Vision-Instruct
# export MODEL_DIR=Qwen/Qwen-7B
# export MODEL_DIR=Qwen/Qwen1.5-0.5B
# export MODEL_DIR=Qwen/Qwen2-7B-instruct
# export MODEL_DIR=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/Qwen/Qwen1.5-MoE-A2.7B
# export MODEL_DIR=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/EleutherAI/gpt-j-6b
# export MODEL_DIR=THUDM/chatglm3-6b
# export MODEL_DIR=microsoft/phi-2
# export MODEL_DIR=microsoft/Phi-3-mini-4k-instruct
# export MODEL_DIR=microsoft/Phi-3-mini-128k-instruct
# export MODEL_DIR=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/mistralai/Mistral-7B-v0.1
# export MODEL_DIR=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/mistralai/Mixtral-8x7B-Instruct-v0.1
# export MODEL_DIR=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/CohereForAI/c4ai-command-r-v01
# export MODEL_DIR=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/CohereForAI/c4ai-command-r-plus
# export MODEL_DIR=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/grok_layer_num_3
# export MODEL_DIR=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/dbrx-instruct
# export MODEL_DIR=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/deepseek-ai/deepseek-moe-16b-chat

echo -n "--------------------------------------------\n"
echo -n "Without Quantization"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --skip_quantization

echo -n "--------------------------------------------\n"
echo -n "W Int8 A Int8 Per Tensor Sym"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --quant_scheme w_int8_a_int8_per_tensor_sym \
                          --num_calib_data 128 \
                          # --model_export onnx
                          # --device cpu \
                          # --data_type bfloat16
                          # --model_export torch_compile
                          # --multi_gpu

echo -n "--------------------------------------------\n"
echo -n "W Uint8 A Uint8 Per Tensor Sym"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --quant_scheme w_uint8_a_uint8_per_tensor_asym \
                          --num_calib_data 128 \
                          # --model_export onnx
                          # --device cpu \
                          # --data_type bfloat16
                          # --model_export torch_compile
                          # --multi_gpu

echo -n "--------------------------------------------\n"
echo -n "W Int8 A Int8 Per Tensor  Sym Dynamic"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --quant_scheme w_int8_a_int8_per_tensor_sym_dynamic \
                          --num_calib_data 128
                          # --multi_gpu

echo -n "--------------------------------------------\n"
echo -n "W FP8 A FP8 KV_Cache FP8"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --quant_scheme w_fp8_a_fp8 \
                          --kv_cache_dtype fp8 \
                          --num_calib_data 128
                          # --model_export hf_format
                          # --multi_gpu

echo -n "--------------------------------------------\n"
echo -n "W FP8 A FP8"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --quant_scheme w_fp8_a_fp8 \
                          --num_calib_data 128 \
                          # --model_export onnx
                          # --model_export hf_format
                          # --multi_gpu

echo -n "--------------------------------------------\n"
echo -n "W FP8 A FP8 O FP8"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --quant_scheme w_fp8_a_fp8_o_fp8 \
                          --num_calib_data 128 \
                          # --model_export onnx
                          # --model_export hf_format
                          # --multi_gpu

echo -n "--------------------------------------------\n"
echo -n "W Int4 Per Channel Sym"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --quant_scheme w_int4_per_channel_sym \
                          --num_calib_data 128 \
                          # --model_export onnx
                          # --multi_gpu

echo -n "--------------------------------------------\n"
echo -n "W Int4 Per Group Sym"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --quant_scheme w_int4_per_group_sym \
                          --num_calib_data 128 \
                          # --model_export onnx
                          # --model_export hf_format
                          # --multi_gpu

echo -n "--------------------------------------------\n"
echo -n "W UInt4 Per Group Asym"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --quant_scheme w_uint4_per_group_asym \
                          --num_calib_data 128 \
                          # --model_export onnx
                          # --multi_gpu

echo -n "--------------------------------------------\n"
echo -n "W UInt4 A Bfloat16 Per Group Asym"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --quant_scheme w_uint4_a_bfloat16_per_group_asym \
                          --num_calib_data 128 \
                          # --model_export onnx
                          # --multi_gpu

echo -n "--------------------------------------------\n"
echo -n "W UInt4 Per Group Asym with AWQ"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --quant_scheme w_uint4_per_group_asym \
                          --num_calib_data 128 \
                          --quant_algo awq \
                          --dataset pileval_for_awq_benchmark \
                          --seq_len 512 \
                          # --model_export onnx
                          # --model_export hf_format
                          # --multi_gpu

echo -n "--------------------------------------------\n"
echo -n "W UInt4 Per Group Asym with GPTQ"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --quant_scheme w_uint4_per_group_asym \
                          --num_calib_data 128 \
                          --quant_algo gptq \
                          --dataset wikitext_for_gptq_benchmark \
                          --seq_len 2048 \
                          # --model_export onnx
                          # --multi_gpu

echo -n "--------------------------------------------\n"
echo -n "W UInt4 Per Group Asym with Qronos"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --quant_scheme w_uint4_per_group_asym \
                          --num_calib_data 128 \
                          --quant_algo qronos \
                          --dataset wikitext_for_gptq_benchmark \
                          --seq_len 2048 \
                          # --model_export hf_format
                          # --multi_gpu

echo -n "--------------------------------------------\n"
echo -n "W UInt4 Per Group Asym with SmoothQuant"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --quant_scheme w_uint4_per_group_asym \
                          --num_calib_data 128 \
                          --quant_algo smoothquant \
                          --dataset pileval_for_awq_benchmark \
                          --seq_len 512 \
                          # --model_export onnx
                          # --multi_gpu
