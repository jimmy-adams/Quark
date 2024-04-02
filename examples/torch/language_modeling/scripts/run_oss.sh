set -e
export CUDA_VISIBLE_DEVICES=7
# export MODEL_DIR=facebook/opt-125m
export MODEL_DIR=/group/ossdphi_algo_scratch_07/zhaofeng/models/huggingface_pretrained_models/meta-llama/Llama-2-7b/ 

echo -n "--------------------------------------------\n"
echo -n "Without Quantization"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --calib_size 128 \
                          --skip_quantization

echo -n "--------------------------------------------\n"
echo -n "W Int4 Per Tensor"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --w_dtype int4 \
                          --calib_size 128

echo -n "--------------------------------------------\n"
echo -n "W Int4 A Bfloat16 Per Tensor"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --w_dtype int4 \
                          --a_dtype bfloat16 \
                          --calib_size 128

echo -n "--------------------------------------------\n"
echo -n "W Int8 A Int8 Per Tensor"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --w_dtype int8 \
                          --a_dtype int8 \
                          --calib_size 128 

echo -n "--------------------------------------------\n"
echo -n "W Int8 A Int8 Per Tensor Dynamic"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --w_dtype int8 \
                          --a_dtype int8 \
                          --calib_size 128 \
                          --dynamic_quantization True

echo -n "--------------------------------------------\n"
echo -n "W FP8 A FP8 KV_Cache FP8"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --w_dtype fp8 \
                          --a_dtype fp8 \
                          --kv_cache_dtype fp8 \
                          --calib_size 128 \

echo -n "--------------------------------------------\n"
echo -n "W Int4 Per Channel"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --w_dtype int4 \
                          --calib_size 128 \
                          --qscheme per_channel \

echo -n "--------------------------------------------\n"
echo -n "W Int4 Per Group"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --w_dtype int4 \
                          --calib_size 128 \
                          --qscheme per_group \
                          --group_size 128

echo -n "--------------------------------------------\n"
echo -n "W Int4 Per Group with AWQ"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --w_dtype int4 \
                          --calib_size 128 \
                          --qscheme per_group \
                          --group_size 128 \
                          --quant_algo awq \
                          --dataset pileval \
                          --seq_len 512

echo -n "--------------------------------------------\n"
echo -n "W Int4 Per Group with GPTQ"
CUDA_VISIBLE_DEVICES=4 python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --w_dtype int4 \
                          --calib_size 128 \
                          --qscheme per_group \
                          --group_size 128 \
                          --quant_algo gptq \
                          --dataset wikitext \
                          --seq_len 2048 

echo -n "--------------------------------------------\n"
echo -n "W Int4 Per Group with SmoothQuant"
CUDA_VISIBLE_DEVICES=4 python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --w_dtype int4 \
                          --calib_size 128 \
                          --qscheme per_group \
                          --group_size 128 \
                          --quant_algo smoothquant \
                          --dataset pileval \
                          --seq_len 512
