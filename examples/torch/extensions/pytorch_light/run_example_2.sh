model_path="/group/modelzoo/sequence_learning/weights/nlp-pretrained-model/opt_125m_pretrained_pytorch"
dataset_path="/group/ossdphi_algo_scratch_06/meng/pytorch-light/examples/calib/hf_llm/"
CUDA_VISIBLE_DEVICES="1" python quantize_quark.py \
--model opt-125m \
--model_path ${model_path} \
--seqlen 2048 \
--dataset_path ${dataset_path} \
--eval \
--export \
--example bfp16
