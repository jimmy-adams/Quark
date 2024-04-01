CUDA_VISIBLE_DEVICES=5 python3 quantize_quark.py --model_dir /group/ossdphi_algo_scratch_07/zhaofeng/models/huggingface_pretrained_models/meta-llama/Llama-2-7b/ \
                                                 --output_dir output_dir \
                                                 --w_dtype int4 \
                                                 --calib_size 128 \
                                                 --qscheme per_group \
                                                 --group_size 128 \
                                                 --export_safetensors True \
                                                 --quant_algo awq \
                                                 --dataset pileval \
                                                 --seq_len 512
