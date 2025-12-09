# TODO (meng): Use HF_HOME instead of /group/...
#              The path should be /group/amdneuralopt/huggingface/... instead of /group/ossmodelzoo/... or /group/ossdphi_algo_scratch_06/...
model_path=/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/meta-llama/Llama-2-7b
dataset_path=/group/ossdphi_algo_scratch_06/meng/pytorch-light/examples/calib/hf_llm/
export CUDA_VISIBLE_DEVICES=2;python quantize_quark.py \
--model llama-7b \
--model_path ${model_path} \
--seqlen 4096 \
--dataset_path ${dataset_path} \
--export \
--eval
