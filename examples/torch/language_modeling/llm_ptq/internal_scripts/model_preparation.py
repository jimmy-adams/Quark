#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import torch.nn as nn

# Attention, please keep this constant in the alphabetic order of model names.
MODEL_NAME_KV_LAYERS_MAP = {
    "chatglm": ["*query_key_value"],
    "cohere": ["*k_proj", "*v_proj"],
    "dbrx": ["*Wqkv"],
    "deepseek": ["*k_proj", "*v_proj"],
    "deepseekv2v3": ["*kv_b_proj"],
    "gemma2": ["*k_proj", "*v_proj"],
    "gemma3": ["*language_model.*k_proj", "*language_model.*v_proj"],
    "gemma3_text": ["*k_proj", "*v_proj"],
    "gptj": ["*k_proj", "*v_proj"],
    "gptoss": ["*k_proj", "*v_proj"],
    "granitemoehybrid": ["*k_proj", "*v_proj"],
    "grok": ["*k_proj", "*v_proj"],
    "llama": ["*k_proj", "*v_proj"],
    "llama4": ["*language_model.*.k_proj", "*language_model.*.v_proj"],
    "mistral": ["*k_proj", "*v_proj"],
    "mixtral": ["*k_proj", "*v_proj"],
    "mllama": ["*language_model.*k_proj", "*language_model.*v_proj"],
    "opt": ["*k_proj", "*v_proj"],
    "phi": ["*k_proj", "*v_proj"],
    "phi3": ["*qkv_proj"],
    "qwen": ["*c_attn"],
    "qwen2": ["*k_proj", "*v_proj"],
    "qwen2_moe": ["*k_proj", "*v_proj"],
    "qwen3": ["*k_proj", "*v_proj"],
    "qwen3_moe": ["*k_proj", "*v_proj"],
    "qwen3_vl_moe": ["*k_proj", "*v_proj"],
}

# Attention, please keep this constant in the alphabetic order of model names.
MODEL_NAME_Q_LAYERS_MAP = {
    "chatglm": "*query_key_value",
    "cohere": "*q_proj",
    "dbrx": ["*Wqkv"],
    "deepseek": "*q_proj",
    "deepseekv2v3": ["*q_a_proj", "*q_b_proj"],
    "gemma3": "*language_model.*q_proj",
    "gemma3_text": "*q_proj",
    "gptj": "*q_proj",
    "granitemoehybrid": "*q_proj",
    "grok": "*q_proj",
    "llama": "*q_proj",
    "llama4": "*language_model.*.q_proj",
    "mistral": "*q_proj",
    "mixtral": "*q_proj",
    "mllama": "*self_attn.q_proj",
    "opt": "*q_proj",
    "phi": "*q_proj",
    "phi3": "*qkv_proj",
    "qwen2": "*q_proj",
    "qwen2_moe": "*q_proj",
    "qwen3": "*q_proj",
    "qwen3_moe": "*q_proj",
    "qwen3_vl_moe": "*q_proj",
}

# Attention, please keep this constant in the alphabetic order of model names.
MODEL_NAME_EXCLUDE_LAYERS_MAP = {
    "chatglm": ["transformer.output_layer"],
    "cohere": ["lm_head"],
    "dbrx": ["lm_head", "*router.layer"],
    "deepseek": ["lm_head", "*.gate"],
    "deepseekv2v3": ["lm_head", "*self_attn*", "*mlp.gate"],  # quant mlp and moe, excluding attn
    "gemma2": ["lm_head"],
    "gemma3": ["*vision_tower*", "*multi_modal_projector*", "*lm_head"],
    "gemma3_text": ["*lm_head"],
    "gptj": ["lm_head"],
    "gptoss": ["*lm_head", "*router*"],
    "granitemoehybrid": ["*lm_head"],
    "grok": ["lm_head", "*.gate"],
    "instella": ["lm_head"],
    "llama": ["lm_head"],
    "llama4": [
        "multi_modal_projector*",
        "*feed_forward.router*",
        "vision_model*",
        "*lm_head",
    ],  # quant language only, excluding vision part
    "mistral": ["lm_head"],
    "mixtral": ["lm_head", "*.gate"],
    "mllama": ["*lm_head", "*patch_embedding", "multi_modal_projector"],
    "olmo": ["lm_head"],
    "opt": ["lm_head"],
    "phi": ["lm_head"],
    "phi3": ["lm_head"],
    "qwen": ["lm_head"],
    "qwen2": ["lm_head"],
    "qwen2_moe": ["lm_head", "*.gate", "*.shared_expert_gate"],
    "qwen3": ["lm_head"],
    "qwen3_moe": ["lm_head", "*.gate"],
    "qwen3_vl_moe": ["lm_head", "*mlp.gate", "*.visual.*"],
}

# Attention, please keep this constant in the alphabetic order of model names.
MOE_MODEL_NAME_EXPERTS_LAYERS_MAP = {
    "deepseek": ["*.mlp.experts.*"],
    "grok-1": ["*.moe_block.experts.*"],
    "llama4": ["*feed_forward.experts*", "*feed_forward.shared_expert*"],
    "qwen2_moe": ["*mlp.experts*", "*mlp.shared_expert*"],
    "qwen3_moe": ["*mlp.experts*"],
    "qwen3_vl_moe": ["*mlp.experts*"],
}

MODEL_NAME_PATTERN_MAP = {
    # example model: zai-org/chatglm3-6b
    "ChatGLMForConditionalGeneration": "chatglm",
    # example model: CohereLabs/c4ai-command-r-08-2024
    "CohereForCausalLM": "cohere",
    # example model: databricks/dbrx-instruct
    "DbrxForCausalLM": "dbrx",
    # example model: deepseek-ai/deepseek-moe-16b-base
    "DeepseekForCausalLM": "deepseek",
    # example model: deepseek-ai/DeepSeek-V2
    "DeepseekV2ForCausalLM": "deepseekv2v3",
    # example model: deepseek-ai/DeepSeek-V3
    "DeepseekV3ForCausalLM": "deepseekv2v3",
    # example model: google/gemma-2-2b-it
    "Gemma2ForCausalLM": "gemma2",
    # example model: google/gemma-3-1b-it
    "Gemma3ForCausalLM": "gemma3_text",
    # example model: google/gemma-3-4b-it
    "Gemma3ForConditionalGeneration": "gemma3",
    # example model: EleutherAI/gpt-j-6B
    "GPTJForCausalLM": "gptj",
    # example model: openai/gpt-oss-20b
    "GptOssForCausalLM": "gptoss",
    # example model: ibm-granite/granite-4.0-h-1b
    "GraniteMoeHybridForCausalLM": "granitemoehybrid",
    # example model: hpcai-tech/grok-1
    "Grok1ModelForCausalLM": "grok-1",
    # example model: amd/Instella-3B
    "InstellaForCausalLM": "instella",
    # example model: meta-llama/Llama-2-7b-hf
    "LlamaForCausalLM": "llama",
    # example model: meta-llama/Llama-4-Scout-17B-16E-Instruct
    "Llama4ForConditionalGeneration": "llama4",
    # example model: mistralai/Mistral-7B-v0.1
    "MistralForCausalLM": "mistral",
    # example model: mistralai/Mixtral-8x7B-Instruct-v0.1
    "MixtralForCausalLM": "mixtral",
    # example model: meta-llama/Llama-3.2-11B-Vision-Instruct
    "MllamaForConditionalGeneration": "mllama",
    # example model: allenai/OLMo-7B
    "OLMoForCausalLM": "olmo",
    # example model: facebook/opt-125m
    "OPTForCausalLM": "opt",
    # example model: microsoft/phi-1_5
    "PhiForCausalLM": "phi",
    # example model: microsoft/Phi-3-mini-4k-instruct
    "Phi3ForCausalLM": "phi3",
    # example model: Qwen/Qwen-14B
    "QWenLMHeadModel": "qwen",
    # example model: Qwen/Qwen2-7B-Instruct
    "Qwen2ForCausalLM": "qwen2",
    # example model: Qwen/Qwen1.5-MoE-A2.7B
    "Qwen2MoeForCausalLM": "qwen2_moe",
    # example model: Qwen/Qwen3-8B
    "Qwen3ForCausalLM": "qwen3",
    # example model: Qwen/Qwen3-30B-A3B-Thinking-2507
    "Qwen3MoeForCausalLM": "qwen3_moe",
    # example model: Qwen/Qwen3-VL-30B-A3B-Instruct
    "Qwen3VLMoeForConditionalGeneration": "qwen3_vl_moe",
}


def get_model_type(model: nn.Module) -> str:
    for k, v in MODEL_NAME_PATTERN_MAP.items():
        if k.lower() in type(model).__name__.lower():
            return v
    print(f"\n[INFO]: This model: {type(model).__name__.lower()} has not been tested with the example provided!")
    print("        There may be risks associated with model loading, algorithm configuration, and exporting.")
    print("        However, this does not mean that Quark definitively does not support this model.")
    print(
        "        If you choose to run this model, please add the model information to the `get_model_type` function in utils/model_preparation.py."
    )
    exit(2)
