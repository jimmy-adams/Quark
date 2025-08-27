import pytest
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from quark.shares.utils.testing_utils import require_accelerate, require_torch_cuda, torch_device
from quark.torch import ModelQuantizer
from quark.torch.quantization import Uint4PerChannelSpec, load_quant_algo_config_from_file
from quark.torch.quantization.config.config import Config, QuantizationConfig

UINT4_PER_CHANNEL_ASYM_SPEC = Uint4PerChannelSpec(
    symmetric=False, scale_type="float", round_method="half_even", ch_axis=0, is_dynamic=False
).to_quantization_spec()
W_UINT4_PER_CHANNEL_ASYM_CONFIG = QuantizationConfig(weight=UINT4_PER_CHANNEL_ASYM_SPEC)


def get_dataloader(model_name="facebook/opt-125m", device=torch_device):
    text = "Hello, how are you?"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenized_outputs = tokenizer(text, return_tensors="pt")
    calib_dataloader = DataLoader(tokenized_outputs["input_ids"].to(device))
    return calib_dataloader


@require_torch_cuda
@require_accelerate
@pytest.mark.require_dual_gpu
@pytest.mark.accelerate_test
def test_awq_parallel():
    def quantize_model(is_parallel=False):
        # get model
        model_kwargs = {"torch_dtype": "auto", "max_memory": {0: "0.5GB", 1: "0.5GB", "cpu": "100GB"}}
        model = AutoModelForCausalLM.from_pretrained(
            "facebook/opt-125m", device_map="auto", **model_kwargs, trust_remote_code=True
        )
        model.eval()
        calib_dataloader = get_dataloader("facebook/opt-125m", model.device)

        # get config
        config_path = "./test_for_torch/configs/gqa_model/opt"
        algo_config = load_quant_algo_config_from_file(config_path + "/awq_config.json")
        algo_config.is_parallel = is_parallel

        # apply algorithm
        quant_config = Config(
            global_quant_config=W_UINT4_PER_CHANNEL_ASYM_CONFIG, algo_config=[algo_config], exclude=["lm_head", "*gate"]
        )
        quantizer = ModelQuantizer(quant_config)
        quant_model = quantizer._apply_advanced_quant_algo(quantizer._prepare_model(model), calib_dataloader)
        return quant_model

    par_model = quantize_model(is_parallel=True)
    seq_model = quantize_model(is_parallel=False)

    for (n1, p1), (n2, p2) in zip(seq_model.named_parameters(), par_model.named_parameters(), strict=False):
        assert n1 == n2
        assert torch.allclose(p1, p2, atol=5e-3), f"Parameter {n1} values don't match"


if __name__ == "__main__":
    test_awq_parallel()
