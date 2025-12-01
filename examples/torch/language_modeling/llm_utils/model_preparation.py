#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import os
import random

import numpy as np
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    Llama4ForCausalLM,
    Llama4ForConditionalGeneration,
    MllamaForConditionalGeneration,
)
from transformers.models.dbrx.modeling_dbrx import DbrxExperts, DbrxForCausalLM
from transformers.models.llama4.modeling_llama4 import Llama4TextMoe

from quark.shares.utils.import_utils import is_transformers_version_higher_or_equal

if is_transformers_version_higher_or_equal("4.55.1"):
    from transformers import Mxfp4Config
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssExperts, GptOssTopKRouter
    from transformers.models.granitemoehybrid.modeling_granitemoehybrid import GraniteMoeHybridMoE

if is_transformers_version_higher_or_equal("4.57.0"):
    from transformers import Qwen3VLMoeForConditionalGeneration
    from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoeTextExperts

import psutil
import torch
import torch.nn as nn
from module_replacement.dbrx_expert import DbrxExperts_
from module_replacement.replacement_utils import (
    replace_gptoss_experts_with_linear,
    replace_gptoss_topkrouter_with_linear,
    replace_granite_moe_experts_with_linear,
    replace_llama4_experts_with_sequential,
    replace_qwen3vlmoe_experts_with_linear,
)

from quark.torch.utils import setattr_recursive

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


def get_tokenizer(
    ckpt_path: str, max_seq_len: int = 2048, model_type: str | None = None, trust_remote_code: bool = True
) -> AutoTokenizer:
    print(f"Initializing tokenizer from {ckpt_path}")
    tokenizer = AutoTokenizer.from_pretrained(ckpt_path, padding_side="left", trust_remote_code=trust_remote_code)
    if model_type and model_type in ["qwen", "qwen2"]:
        # qwen2 use token id 151643 as pad and eos tokens
        tokenizer.pad_token = tokenizer.convert_ids_to_tokens(151643)
        tokenizer.eos_token = tokenizer.convert_ids_to_tokens(151643)

    if tokenizer.pad_token != "<unk>":
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    assert tokenizer.pad_token is not None, f"Pad token for {model_type} cannot be set!"

    return tokenizer


# TODO: we should implement a proper model patcher in quark namespace, well tested, with well supported cases / modularity. This if/else design is not tractable.
def prepare_for_moe_quant(model: nn.Module, quant_algo: list[str] | None = None):
    if isinstance(model, (DbrxForCausalLM, Llama4ForConditionalGeneration, Llama4ForCausalLM)):
        for name, module in model.named_modules(remove_duplicate=False):
            if isinstance(module, DbrxExperts):
                new_experts = DbrxExperts_.from_float(module)
                setattr_recursive(model, name, new_experts)
                print(f"Module {name} has been replaced")
            elif isinstance(module, Llama4TextMoe):
                replace_llama4_experts_with_sequential(module, model.config.text_config)
    elif model.config.model_type == "gpt_oss":
        use_awq = True if quant_algo is not None and "awq" in quant_algo else False
        for name, module in tqdm(
            model.named_modules(remove_duplicate=False),
            desc="Replacing GptOssExperts implementation to use torch.nn.Linear for quantization",
        ):
            if isinstance(module, GptOssExperts):
                replace_gptoss_experts_with_linear(experts_module=module, use_awq=use_awq)

            if isinstance(module, GptOssTopKRouter):
                replace_gptoss_topkrouter_with_linear(router=module)
    elif model.config.model_type == "granitemoehybrid":
        for name, module in model.named_modules(remove_duplicate=False):
            if isinstance(module, GraniteMoeHybridMoE):
                replace_granite_moe_experts_with_linear(module)
    elif model.config.model_type == "qwen3_vl_moe":
        for name, module in model.named_modules(remove_duplicate=False):
            if isinstance(module, Qwen3VLMoeTextExperts):
                replace_qwen3vlmoe_experts_with_linear(module)


def revert_model_patching(model: nn.Module) -> None:
    if model.config.model_type == "gpt_oss":
        for name, module in model.named_modules(remove_duplicate=False):
            if isinstance(module, GptOssTopKRouter):
                if not hasattr(module, "linear"):
                    # gpt_oss router should normally be replaced by an nn.Linear, e.g. to quantize it or to apply offline rotations on it. However, it is not strictly required.
                    continue
                else:
                    if not isinstance(module.linear, nn.Linear):
                        # Case where the router is quantized.
                        # We leave the state_dict as `router.linear.weight`, `router.linear.bias`.
                        continue

                weight = module.linear.weight
                bias = module.linear.bias
                device = module.linear.weight.device

                with torch.device(device):
                    router = GptOssTopKRouter(model.config)
                    router.weight = weight
                    router.bias = bias

                setattr_recursive(model, name, router)


def get_model(
    ckpt_path: str,
    data_type: str = "auto",
    device: str = "cuda",
    multi_gpu: bool = False,
    multi_device=False,
    attn_implementation: str = "eager",
    trust_remote_code: bool = True,
) -> tuple[nn.Module, torch.dtype]:
    if data_type == "float16":
        model_dtype = torch.float16
    elif data_type == "bfloat16":
        model_dtype = torch.bfloat16
    elif data_type == "float32":
        model_dtype = torch.float32
    elif data_type == "auto":
        model_dtype = data_type
    else:
        raise ValueError(f"{data_type} not support for current model")
    config = AutoConfig.from_pretrained(ckpt_path, trust_remote_code=trust_remote_code)
    max_memory = None
    if multi_device:
        device = "auto"
        max_memory = get_device_max_memory()
    if multi_gpu:
        device = "auto"
    if config.model_type == "mllama":
        model = MllamaForConditionalGeneration.from_pretrained(
            ckpt_path,
            device_map=device,
            torch_dtype=model_dtype,
            max_memory=max_memory,
            trust_remote_code=trust_remote_code,
            attn_implementation=attn_implementation,
        )
    elif config.model_type == "llama4":
        model = Llama4ForConditionalGeneration.from_pretrained(
            ckpt_path,
            device_map=device,
            torch_dtype=model_dtype,
            max_memory=max_memory,
            trust_remote_code=trust_remote_code,
            attn_implementation=attn_implementation,
        )
    elif config.model_type == "gpt_oss":
        quantization_config = Mxfp4Config(dequantize=True)
        model = AutoModelForCausalLM.from_pretrained(
            ckpt_path,
            device_map=device,
            torch_dtype=model_dtype,
            max_memory=max_memory,
            trust_remote_code=trust_remote_code,
            attn_implementation=attn_implementation,
            quantization_config=quantization_config,
        )
        if (
            trust_remote_code
            and hasattr(model, "register_for_auto_class")
            and hasattr(config, "auto_map")
            and "AutoModelForCausalLM" in config.auto_map
        ):
            model.register_for_auto_class("AutoModelForCausalLM")
    elif config.model_type == "qwen3_vl_moe":
        model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
            ckpt_path,
            device_map=device,
            torch_dtype=model_dtype,
            max_memory=max_memory,
            trust_remote_code=trust_remote_code,
            attn_implementation=attn_implementation,
        )
    else:
        try:
            model = AutoModelForCausalLM.from_pretrained(
                ckpt_path,
                device_map=device,
                torch_dtype=model_dtype,
                max_memory=max_memory,
                trust_remote_code=trust_remote_code,
                attn_implementation=attn_implementation,
            )
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(
                ckpt_path,
                device_map=device,
                torch_dtype=model_dtype,
                max_memory=max_memory,
                trust_remote_code=trust_remote_code,
            )
        if (
            trust_remote_code
            and hasattr(model, "register_for_auto_class")
            and hasattr(config, "auto_map")
            and "AutoModelForCausalLM" in config.auto_map
        ):
            model.register_for_auto_class("AutoModelForCausalLM")
    if multi_device and hasattr(model, "hf_device_map"):
        print("device_map:", model.hf_device_map)
    # For certain models, the attribute model.config._name_or_path is an empty string; enforce the setting here.
    model.config._name_or_path = ckpt_path

    model.eval()
    model_dtype = next(model.parameters()).dtype

    return model, model_dtype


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
    return model.config.model_type


def save_model(model: nn.Module, tokenizer: AutoTokenizer, save_dir: str) -> None:
    model.save_pretrained(save_dir, safe_serialization=True)
    if tokenizer is None and getattr(model.config, "_name_or_path", None):
        try:
            tokenizer = AutoTokenizer.from_pretrained(model.config._name_or_path, trust_remote_code=True)
            print(f"Save the tokenizer from pretrained: {model.config._name_or_path}")
        except Exception as e:
            print(f"An error occurred when loading tokenizer: {e}")
    if tokenizer is not None:
        tokenizer.save_pretrained(save_dir)


def set_seed(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def get_device_max_memory() -> dict[int | str, int | str]:
    for i in range(torch.cuda.device_count()):
        _ = torch.tensor([0], device=i)
        cuda_avail_memory = {i: torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())}
        cpu_avail_memory = psutil.virtual_memory().available
        max_memory = {}
        for cuda_num, cuda_memory in cuda_avail_memory.items():
            cuda_memory_gb = cuda_memory / (10**9)
            print(f"GPU{cuda_num} cuda_avail_memory: {cuda_memory_gb:.1f}GB")
            if cuda_num == 0:
                # The ratio is an experience value that you can manually adjust yourself.
                gpu0_ratio = 0.5 if cuda_memory_gb > 30 else 0.3
                max_memory[cuda_num] = f"{cuda_memory_gb * gpu0_ratio:.1f}GB"
            else:
                other_ratio = 0.875 if cuda_memory_gb > 30 else 0.7
                max_memory[cuda_num] = f"{cuda_memory_gb * other_ratio:.1f}GB"
        print(f"cpu_avail_memory: {cpu_avail_memory / (10**9):.1f}GB")
        cpu_ratio = 0.875
        max_memory["cpu"] = f"{cpu_avail_memory / (10**9) * cpu_ratio:.1f}GB"
        print("final_use_model_kwargs: ", max_memory)
        # max_memory =  {0: '0.1GB', 'cpu': '100GB'}

    return max_memory
