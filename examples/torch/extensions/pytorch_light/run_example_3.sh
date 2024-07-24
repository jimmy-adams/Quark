model_path=/group/modelzoo/sequence_learning/weights/nlp-pretrained-model/opt_125m_pretrained_pytorch
dataset_path=/group/ossdphi_algo_scratch_06/meng/pytorch-light/examples/calib/hf_llm/

export CUDA_VISIBLE_DEVICES=0,5,6;
python quantize_quark.py \
    --model opt-125m \
    --model_path ${model_path} \
    --seqlen 1024 \
    --eval \
    --example brecq \
    --dataset_path ${dataset_path}
