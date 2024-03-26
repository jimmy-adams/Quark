CUDA_VISIBLE_DEVICES=5 python3 quantize_quark.py --model_dir /group/ossdphi_algo_scratch_07/zhaofeng/models/huggingface_pretrained_models/meta-llama/Llama-2-7b/ \
                                                 --output_dir output_dir \
                                                 --w_dtype int8 \
                                                 --a_dtype int8 \
                                                 --do_eval True \
                                                 --do_quantize True \
                                                 --dynamic_quantization True
