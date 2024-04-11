#
# Copyright 2019 Xilinx Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import torch
import argparse
from dataclasses import replace
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from quark.torch.quantization.config.config import QuantizationConfig, Config
from quark.torch.quantization.config.custom_config import FP8_PER_TENSOR_SPEC, \
                                                        DEFAULT_WFP8_AFP8_PER_TENSOR_CONFIG, \
                                                        DEFAULT_WINT4_PER_TENSOR_CONFIG, \
                                                        DEFAULT_WINT8_AINT8_PER_TENSOR_CONFIG, \
                                                        DEFAULT_WINT4_ABFLOAT16_PER_GROUP_CONFIG, \
                                                        DEFAULT_WINT8_AINT8_PER_TENSOR_DYNAMIC_CONFIG, \
                                                        DEFAULT_WINT4_PER_CHANNEL_CONFIG, \
                                                        DEFAULT_AWQ_CONFIG, \
                                                        DEFAULT_SMOOTH_QUANT_CONFIG, \
                                                        DEFAULT_GPTQ_CONFIG,\
                                                        DEFAULT_WINT4_PER_GROUP_CONFIG, \
                                                        DEFAULT_FLOAT16_CONFIG

from data_preparation import get_calib_dataloader


def get_config(args, model_type=None):

    quant_config = None
    if args.quant_scheme == 'w_fp8_a_fp8':
        quant_config = Config(global_quant_config=DEFAULT_WFP8_AFP8_PER_TENSOR_CONFIG)
    elif args.quant_scheme == 'w_int4_per_tensor':
        quant_config = Config(global_quant_config=DEFAULT_WINT4_PER_TENSOR_CONFIG)
    elif args.quant_scheme == 'w_int4_per_channel':
        quant_config = Config(global_quant_config=DEFAULT_WINT4_PER_CHANNEL_CONFIG, )
    elif args.quant_scheme == 'w_int4_per_group':
        if args.quant_algo == 'awq':
            quant_config = DEFAULT_AWQ_CONFIG
            algo_config_file = 'models/' + model_type + '/awq_config.json'
            with open(algo_config_file, 'r') as file:
                algo_config_info = json.load(file)
            quant_config.algo_config.scaling_layers = algo_config_info['scaling_layers']
            quant_config.algo_config.model_decoder_layers = algo_config_info['model_decoder_layers']
            quant_config.algo_config.embedding_layers = algo_config_info['embedding_layers']
        elif args.quant_algo == 'smoothquant':
            quant_config = DEFAULT_SMOOTH_QUANT_CONFIG
            algo_config_file = 'models/' + model_type + '/awq_config.json'
            with open(algo_config_file, 'r') as file:
                algo_config_info = json.load(file)
            quant_config.algo_config.scaling_layers = algo_config_info['scaling_layers']
            quant_config.algo_config.model_decoder_layers = algo_config_info['model_decoder_layers']
            quant_config.algo_config.embedding_layers = algo_config_info['embedding_layers']
        elif args.quant_algo == 'gptq':
            quant_config = DEFAULT_GPTQ_CONFIG
            algo_config_file = 'models/' + model_type + '/gptq_config.json'
            with open(algo_config_file, 'r') as file:
                algo_config_info = json.load(file)
            quant_config.algo_config.inside_layer_modules = algo_config_info['inside_layer_modules']
            quant_config.algo_config.model_decoder_layers = algo_config_info['model_decoder_layers']
            quant_config.algo_config.embedding_layers = algo_config_info['embedding_layers']
        else:
            quant_config = Config(global_quant_config=DEFAULT_WINT4_PER_GROUP_CONFIG)
    elif args.quant_scheme == 'w_int4_a_bfloat16_per_group':
        quant_config = Config(global_quant_config=DEFAULT_WINT4_ABFLOAT16_PER_GROUP_CONFIG)
    elif args.quant_scheme == 'w_int8_a_int8_per_tensor':
        quant_config = Config(global_quant_config=DEFAULT_WINT8_AINT8_PER_TENSOR_CONFIG)
    elif args.quant_scheme == 'w_int8_a_int8_per_tensor_dynamic':
        quant_config = Config(global_quant_config=DEFAULT_WINT8_AINT8_PER_TENSOR_DYNAMIC_CONFIG)
    else:
        quant_config = Config(global_quant_config=DEFAULT_FLOAT16_CONFIG)
    if args.kv_cache_dtype is not None:
        if args.kv_cache_dtype == "fp8":
            KV_CACHE_CFG = {
                "*.v_proj":
                QuantizationConfig(input_tensors=FP8_PER_TENSOR_SPEC,
                                   output_tensors=FP8_PER_TENSOR_SPEC,
                                   weight=FP8_PER_TENSOR_SPEC),
                "*.k_proj":
                QuantizationConfig(input_tensors=FP8_PER_TENSOR_SPEC,
                                   output_tensors=FP8_PER_TENSOR_SPEC,
                                   weight=FP8_PER_TENSOR_SPEC),
            }
            quant_config = replace(quant_config, layer_quant_config=KV_CACHE_CFG)

    if model_type in ["llama", 'opt', 'qwen2']:
        EXCLUDE_LAYERS = ["lm_head"]
        quant_config = replace(quant_config, exclude=EXCLUDE_LAYERS)

    # Args checking
    if args.quant_algo is not None and args.quant_scheme != 'w_int4_per_group':
        raise ValueError(f"{args.quant_algo} onlyNone support quant_schema as w_int4_per_group")
    if args.quant_algo is not None and model_type is None:
        raise ValueError(f"{args.quant_algo} not support for current model")
    return quant_config


MODEL_NAME_PATTERN_MAP = {
    "Llama": "llama",
    "Falcon": 'falcon',
    "Mistral": "llama",
    "OPT": "opt",
    "QWen2": 'qwen2',
    "Gemma": 'gemma',
    "ChatGLM": 'chatglm'
}


def get_tokenizer(ckpt_path, max_seq_len=2048, model_type=None):
    print(f"Initializing tokenizer from {ckpt_path}")
    tokenizer = AutoTokenizer.from_pretrained(ckpt_path,
                                              model_max_length=max_seq_len,
                                              padding_side="left",
                                              trust_remote_code=True,
                                              use_fast=False)
    if model_type and model_type == "qwen2":
        # qwen2 use token id 151643 as pad and eos tokens
        tokenizer.pad_token = tokenizer.convert_ids_to_tokens(151643)
        tokenizer.eos_token = tokenizer.convert_ids_to_tokens(151643)

    if tokenizer.pad_token != "<unk>":
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    assert tokenizer.pad_token is not None, f"Pad token for {model_type} cannot be set!"

    return tokenizer


def get_model(ckpt_path, dtype="fp16", device="cuda"):
    print(f"Initializing model from {ckpt_path}")
    if dtype == "bf16" or dtype == "bfloat16":
        dtype = torch.bfloat16
    elif dtype == "fp16" or dtype == "float16":
        dtype = torch.float16
    elif dtype == "fp32" or dtype == "float32":
        dtype = torch.float32
    else:
        raise NotImplementedError(f"Unknown dtype {dtype}")

    model_kwargs = {"torch_dtype": "auto"}
    model = AutoModelForCausalLM.from_pretrained(ckpt_path, device_map="auto", **model_kwargs, trust_remote_code=True)
    model.eval()

    model_dtype = next(model.parameters()).dtype
    if dtype != model_dtype:
        print(f"[WARNING] The manually set model data type is {dtype}, "
              f"but the data type of the HuggingFace model is {model_dtype}.")

    return model


def get_model_type(model):
    for k, v in MODEL_NAME_PATTERN_MAP.items():
        if k.lower() in type(model).__name__.lower():
            return v
    return None


@torch.no_grad()
def ppl_eval(model, testenc, dev):
    # Set sequence length as 2048 for wikitext dataset evaluation
    model.seqlen = 2048
    testenc = testenc.input_ids
    nsamples = testenc.numel() // model.seqlen

    testenc = testenc.to(dev)
    nlls = []
    for i in range(nsamples):
        batch = testenc[:, (i * model.seqlen):((i + 1) * model.seqlen)].to(dev)
        lm_logits = model(batch)['logits']
        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_labels = testenc[:, (i * model.seqlen):((i + 1) * model.seqlen)][:, 1:]
        loss_fct = torch.nn.CrossEntropyLoss()
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        neg_log_likelihood = loss.float() * model.seqlen
        nlls.append(neg_log_likelihood)
    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * model.seqlen))
    print("\nPerplexity: {}".format(ppl.item()))


def main(args):

    # 1. Define original model
    print("\nLoading model ...")
    model = get_model(args.model_dir, args.dtype, args.device)
    model_type = get_model_type(model)
    tokenizer = get_tokenizer(args.model_dir, max_seq_len=args.seq_len, model_type=model_type)

    # 2. Set quantization configuration
    if not args.skip_quantization:
        quant_config = get_config(args, model_type=model_type)

    # 3. Define calibration dataloader
    print("\nLoading dataset ...")
    calib_dataloader = get_calib_dataloader(data=args.dataset,
                                            tokenizer=tokenizer,
                                            batch_size=args.batch_size,
                                            calib_size=args.calib_size,
                                            seqlen=args.seq_len,
                                            device=args.device)

    # 4. In-place replacement with quantized modules in model
    if not args.skip_quantization:
        from quark.torch import AMDTorchQuantizer
        quantizer = AMDTorchQuantizer(quant_config)
        model = quantizer.quantize_model(model, calib_dataloader)

    # 5. Export .json and .safetensors
    if args.export_safetensors:
        print("\nExporting json and safetensors...")
        with torch.inference_mode():
            export_path = args.output_dir

            from quark.torch import AMDTorchExporter
            exporter = AMDTorchExporter(export_path)
            exporter.export_model_config(model,
                                         model_type,
                                         getattr(torch, args.dtype),
                                         export_tensorrt_llm_config=False)

    if args.export_onnx:
        print("\nExporting onnx graph...")
        with torch.inference_mode():
            export_path = args.output_dir
            batch_iter = iter(calib_dataloader)
            input_args = next(batch_iter)

            from quark.torch import AMDTorchExporter
            exporter = AMDTorchExporter(export_path)
            exporter.export_onnx_model(model, input_args)

    # 6. (Optional) Model Evaluation
    if not args.skip_evaluation:
        print("\nEvaluating ...")
        testdata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')
        testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')
        ppl_eval(model, testenc, args.device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_dir",
                        help="Specify where the HuggingFace model is. This example support Llama, OPT models",
                        required=True)
    parser.add_argument("--dataset", help="Dataset for calibration", default="pileval", choices=["pileval", "wikitext"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", help="Model data type.", default="float16")
    parser.add_argument("--seq_len", type=int, help="Sequence length of data", default=512)
    parser.add_argument("--skip_quantization", action='store_true')
    parser.add_argument("--skip_evaluation", action='store_true')

    parser.add_argument("--batch_size", help="Batch size for calibration.", type=int, default=1)
    parser.add_argument("--calib_size", help="Number of samples for calibration.", type=int, default=512)
    parser.add_argument("--group_size", type=int, help="Group size of per_group_quantization", default=1)
    parser.add_argument("--export_safetensors", action='store_true')
    parser.add_argument("--export_onnx", action='store_true')
    parser.add_argument("--output_dir", default="exported_model")

    parser.add_argument("--quant_scheme",
                        help="Supported quant_scheme in the scirpt. \
                            If there is no suitable quantization strategy among the options, \
                            users can customize the quantization configuration according to their own needs. \
                            If None, the model will be quantized by float16",
                        default=None,
                        choices=[
                            "w_fp8_a_fp8", "w_int4_per_tensor", "w_int4_per_channel", "w_int4_per_group",
                            "w_int4_a_bfloat16_per_group", "w_int8_a_int8_per_tensor",
                            "w_int8_a_int8_per_tensor_dynamic", None
                        ])
    parser.add_argument("--kv_cache_dtype", help="KV Cache dtype.", default=None, choices=["fp8", None])
    parser.add_argument("--quant_algo",
                        help="Quantization Algorithms.",
                        default=None,
                        choices=["awq", "smoothquant", "gptq", None])

    args = parser.parse_args()

    main(args)
