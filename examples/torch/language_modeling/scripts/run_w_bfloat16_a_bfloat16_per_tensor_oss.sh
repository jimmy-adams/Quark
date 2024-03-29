CUDA_VISIBLE_DEVICES=2 python3 quantize_quark.py --model_dir /group/ossdphi_algo_scratch_07/zhaofeng/models/huggingface_pretrained_models/meta-llama/Llama-2-7b/ \
                                                 --output_dir output_dir \
                                                 --w_dtype bfloat16 \
                                                 --a_dtype bfloat16 \
                                                 --calib_size 2 \
                                                 --export_onnx True \
                                                 --do_quantize True \
                                                 --do_eval True
