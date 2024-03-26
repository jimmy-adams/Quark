export CUDA_VISIBLE_DEVICES=5
export MODEL_DIR=/group/ossdphi_algo_scratch_07/zhaofeng/models/huggingface_pretrained_models/meta-llama/Llama-2-7b/

echo -n "--------------------------------------------\n"
echo -n "Without Quantization"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --calib_size 512 \
                          --do_eval True 

echo -n "--------------------------------------------\n"
echo -n "W Int4 Per Tensor"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --w_dtype int4 \
                          --calib_size 512 \
                          --do_quantize True \
                          --do_eval True 

echo -n "--------------------------------------------\n"
echo -n "W Int4 Per Group"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --w_dtype int4 \
                          --calib_size 512 \
                          --qscheme per_channel \
                          --group_size 2 \
                          --do_quantize True \
                          --do_eval True 

echo -n "--------------------------------------------\n"
echo -n "W Int4 A Bfloat16 Per Tensor"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --w_dtype int4 \
                          --a_dtype bfloat16 \
                          --calib_size 512 \
                          --do_quantize True \
                          --do_eval True 

echo -n "--------------------------------------------\n"
echo -n "W Int8 A Int8 Per Tensor"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --w_dtype int8 \
                          --a_dtype int8 \
                          --calib_size 512 \
                          --do_quantize True \
                          --do_eval True 

echo -n "--------------------------------------------\n"
echo -n "W Int8 A Int8 Per Group" 
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --w_dtype int8 \
                          --a_dtype int8 \
                          --calib_size 512 \
                          --qscheme per_channel \
                          --group_size 2 \
                          --do_quantize True \
                          --do_eval True 

echo -n "--------------------------------------------\n"
echo -n "W Int8 A Int8 Per Dynamic"
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --w_dtype int8 \
                          --a_dtype int8 \
                          --calib_size 512 \
                          --do_quantize True \
                          --do_eval True \
                          --dynamic_quantization True

echo -n "--------------------------------------------\n"
echo -n "W FP8 A FP8 KV_Cache FP8"  
python3 quantize_quark.py --model_dir $MODEL_DIR \
                          --output_dir output_dir \
                          --w_dtype fp8 \
                          --a_dtype fp8 \
                          --kv_cache_dtype fp8 \
                          --calib_size 512 \
                          --do_quantize True \
                          --do_eval True \
                          --export_safetensors True
