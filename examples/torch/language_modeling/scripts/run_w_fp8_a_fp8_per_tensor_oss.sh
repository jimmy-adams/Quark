CUDA_VISIBLE_DEVICES=1 python3 quantize_quark.py --model_dir /group/ossdphi_algo_scratch_07/zhaofeng/models/huggingface_pretrained_models/meta-llama/Llama-2-7b/ \
                                                 --output_dir output_dir \
                                                 --w_dtype fp8 \
                                                 --a_dtype fp8 \
                                                 --kv_cache_dtype fp8 \
                                                 --calib_size 512 \
                                                 --do_quantize True \
                                                 --do_eval True \
                                                 --export_safetensors True
