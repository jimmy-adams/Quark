#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import sys
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from quark.torch import ModelPruner
from quark.torch.pruning.config import Config, OSSCARConfig

from quark.shares.utils.testing_utils import torch_device

sys.path.append("..")


def get_dataloader(model_name: str, device: torch.device):
    text = "Hello, how are you?"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenized_outputs = tokenizer(text, return_tensors="pt")
    calib_dataloader = DataLoader(tokenized_outputs['input_ids'].to(device))
    return calib_dataloader


def llm_pruning_model(quant_config, model_name="Qwen/Qwen1.5-0.5B", multi_gpu=False):
    # Get pruner
    pruner = ModelPruner(quant_config)

    if multi_gpu:

        model_kwargs = {"torch_dtype": "auto", "max_memory": {0: "0.1GB", "cpu": "100GB"}}

        model = AutoModelForCausalLM.from_pretrained(model_name,
                                                     device_map="auto",
                                                     **model_kwargs,
                                                     trust_remote_code=True)
        model.eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name)
        model.eval()
        model = model.to(torch_device)


    # Get dataloader, if multi_gpu, give the first layer's device
    calib_dataloader = get_dataloader(model_name, model.device)

    pruned_model = pruner.pruning_model(model, calib_dataloader)

    # Inference with pruned model
    for i in calib_dataloader:
        pruned_model(i)

    return pruned_model


def test_smoke_osscar():
    '''
        Pruning Algorithm: OSSCAR
    '''
    pruning_config = Config()

    pruning_config.algo_config = OSSCARConfig()

    pruning_config.algo_config.inside_layer_modules = [
        "self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj", "self_attn.o_proj", "mlp.up_proj", "mlp.gate_proj",
        "mlp.down_proj"
    ]

    pruning_config.algo_config.mlp_pruning_modules = ["mlp.down_proj"]
    pruning_config.algo_config.mlp_scaling_layers = {
        "mlp.down_proj": ["mlp.up_proj", "mlp.gate_proj"],
    }

    pruning_config.algo_config.mlp_pruning_ratio = 0.1

    pruning_config.algo_config.mlp_intermediate_size_name = "intermediate_size"

    pruning_config.algo_config.model_decoder_layers = "model.layers"

    llm_pruning_model(pruning_config)

    pruning_config.algo_config.inside_layer_modules = [
        "self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj", "self_attn.out_proj", "fc1", "fc2"
    ]

    pruning_config.algo_config.mlp_pruning_modules = ["fc2"]
    pruning_config.algo_config.mlp_scaling_layers = {
        "fc2": ["fc1"],
    }
    pruning_config.algo_config.mlp_pruning_ratio = 0.1

    pruning_config.algo_config.mlp_intermediate_size_name = "ffn_dim"

    pruning_config.algo_config.model_decoder_layers = "model.decoder.layers"

    llm_pruning_model(pruning_config, model_name="facebook/opt-125m", multi_gpu=False)
