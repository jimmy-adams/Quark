CUDA_VISIBLE_DEVICES=5 python3 quantize_quark.py --model_dir /group/ossdphi_algo_scratch_07/zhaofeng/models/huggingface_pretrained_models/meta-llama/Llama-2-7b/ \
                                                 --output_dir output_dir \
                                                 --w_dtype int4 \
                                                 --calib_size 512 \
                                                 --qscheme per_channel \
                                                 --group_size 2 \
                                                 --do_quantize True \
                                                 --export_safetensors True \
                                                 --do_eval True 
