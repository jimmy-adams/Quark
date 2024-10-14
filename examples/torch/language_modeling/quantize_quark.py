#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import torch
import torch.nn as nn
import argparse
from typing import Optional, Tuple
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from data_preparation import get_calib_dataloader
from configuration_preparation import get_config, get_export_config

def get_tokenizer(ckpt_path: str, max_seq_len: int = 2048, model_type: Optional[str] = None) -> AutoTokenizer:
    print(f"Initializing tokenizer from {ckpt_path}")
    use_fast = True if model_type == "grok" or model_type == "cohere" else False
    tokenizer = AutoTokenizer.from_pretrained(ckpt_path,
                                              model_max_length=max_seq_len,
                                              padding_side="left",
                                              trust_remote_code=True,
                                              use_fast=use_fast)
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


def get_model(ckpt_path: str, data_type: str = 'auto', device: str = "cuda", multi_gpu: bool = False) -> Tuple[nn.Module, torch.dtype]:
    if multi_gpu:
        device = 'auto'
    if data_type == 'float16':
        model_dtype = torch.float16
    elif data_type == 'bfloat16':
        model_dtype = torch.bfloat16
    elif data_type == 'float32':
        model_dtype = torch.float32
    elif data_type == 'auto':
        model_dtype = data_type
    else:
        raise ValueError(f"{data_type} not support for current model")
    try:
        model = AutoModelForCausalLM.from_pretrained(ckpt_path, device_map=device, torch_dtype=model_dtype, trust_remote_code=True, attn_implementation="eager")
    except Exception as e:
        model = AutoModelForCausalLM.from_pretrained(ckpt_path, device_map=device, torch_dtype=model_dtype, trust_remote_code=True)

    # For certain models, the attribute model.config._name_or_path is an empty string; enforce the setting here.
    model.config._name_or_path = ckpt_path

    model.eval()
    model_dtype = next(model.parameters()).dtype

    return model, model_dtype


def get_model_type(model: nn.Module) -> str:
    MODEL_NAME_PATTERN_MAP = {
        "Llama": "llama",
        "OPT": "opt",
        "Qwen2Moe": "qwen2moe",
        "QWen2": "qwen2",
        "QWen": "qwen",
        "ChatGLM": "chatglm",
        "Phi3": "phi3",
        "Phi": "phi",
        "Mistral": "mistral",
        "Mixtral": "mixtral",
        "GPTJ": "gptj",
        "Grok": "grok",
        "Cohere": "cohere",
        "dbrx": "dbrx",
        "Deepseek": "deepseek"
    }
    for k, v in MODEL_NAME_PATTERN_MAP.items():
        if k.lower() in type(model).__name__.lower():
            return v
    print("\n[INFO]: This model has not been tested with the example provided!")
    print("        There may be risks associated with model loading, algorithm configuration, and exporting.")
    print("        However, this does not mean that Quark definitively does not support this model.")
    print("        If you choose to run this model, please add the model information to the `get_model_type` function in quantize_quark.py.")
    exit(2)


def main(args: argparse.Namespace) -> None:
    # 1. Define original model
    print("\n[INFO]: Loading model ...")
    model, model_dtype = get_model(args.model_dir, args.data_type, args.device, args.multi_gpu)
    model_type = get_model_type(model)
    tokenizer = get_tokenizer(args.model_dir, max_seq_len=args.seq_len, model_type=model_type)

    from quark.shares.utils.log import ScreenLogger
    logger = ScreenLogger(__name__)
    # 2. (Optional) Reload quantized model
    if args.params_load:
        print("\nRestore quantized model from json and safetensors file ...")
        from quark.torch import load_params
        model = load_params(model, json_path=args.json_path, safetensors_path=args.safetensors_path)
        args.skip_quantization = True
    elif args.safetensors_model_reload:
        print("\nRestore quantized model from quark_safetensors file ...")
        from quark.torch import import_model_info
        model = import_model_info(model, model_info_dir=args.safetensors_model_dir)
        args.skip_quantization = True

    # 3. Define calibration dataloader(still need this step for weight only and dynamic quantization in Quark for current version.)
    print("\n[INFO]: Loading dataset ...")
    # When the model is small, accelerate will place it on the last device
    main_device = model.device if args.multi_gpu else args.device
    calib_dataloader = get_calib_dataloader(dataset_name=args.dataset,
                                            tokenizer=tokenizer,
                                            batch_size=1,
                                            num_calib_data=args.num_calib_data,
                                            seqlen=args.seq_len,
                                            device=main_device)

    # 4. Quantization
    if not args.skip_quantization:
        # 4-1. Set quantization configuration
        quant_config = get_config(args, model_type)

        # 4-2. In-place replacement of model modules with quantized versions.
        from quark.torch import ModelQuantizer
        quantizer = ModelQuantizer(quant_config)
        model = quantizer.quantize_model(model, calib_dataloader)

    if args.finetune:
        from train import simple_finetune_quantized_model
        assert args.data_type == "bfloat16"
        assert args.quant_scheme in ["w_uint4_per_group_asym", "w_int4_per_group_sym"]
        use_cache = model.config.use_cache
        model.config.use_cache = False
        simple_finetune_quantized_model(args, model, tokenizer, args.finetune_path)
        model.config.use_cache = use_cache

    # 5. (Optional) Model freeze
    if not args.skip_quantization and (args.model_export is not None or args.params_save or args.torch_compile):
        # If user want to export the quantized model, please freeze the quantized model first
        model = quantizer.freeze(model)

    # 6. (Optional) Model exporting
    if args.model_export is not None:
        from quark.torch import ModelExporter
        export_path = args.output_dir
        export_config = get_export_config(args, model_type)
        exporter = ModelExporter(config=export_config, export_dir=export_path)

        # Export option 1: quark native json-safetensors format
        if "quark_safetensors" in args.model_export:
            print("\n[INFO]: Exporting quark native json and safetensors...")
            with torch.inference_mode():
                quant_config = get_config(args, model_type)
                exporter.export_model_info(model, quant_config=quant_config, tokenizer=tokenizer)
        # Export option 2: vllm adopted .json and .safetensors
        if "vllm_adopted_safetensors" in args.model_export:
            print("\n[INFO]: Exporting vllm adopted json and safetensors...")
            with torch.inference_mode():
                exporter.export_model_info(model, model_type=model_type, model_dtype=model_dtype, export_type="vllm-adopt")
        # Export option 3: onnx
        if "onnx" in args.model_export:
            print("\n[INFO]: Exporting onnx graph...")
            with torch.inference_mode():
                batch_iter = iter(calib_dataloader)
                input_args = next(batch_iter)
                if args.quant_scheme in ["w_int4_per_channel_sym", "w_uint4_per_group_asym", "w_int4_per_group_sym", "w_uint4_a_bfloat16_per_group_asym"]:
                    uint4_int4_flag = True
                else:
                    uint4_int4_flag = False

                exporter.export_onnx_model(model, input_args, uint4_int4_flag=uint4_int4_flag)
        # Export option 4: gguf
        if "gguf" in args.model_export:
            print("\n[INFO]: Exporting gguf model...")
            with torch.inference_mode():
                exporter.export_gguf_model(model, args.model_dir, model_type)

    # 7. (Optional) Torch compile
    if args.torch_compile:
        print("\n[INFO]: Calling PyTorch 2 torch.compile...")
        # Note: The model after torch.compile may not be able to export to other format
        model = torch.compile(model)

    # 8. (Optional) Model Parameters Save
    if args.params_save:
        from quark.torch import save_params
        save_params(model, model_type=model_type, export_dir=args.save_dir)

    # 9. (Optional) Model Evaluation
    if not args.skip_evaluation:
        print("\n[INFO]: Evaluating ...")
        testdata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True,)

        if args.num_eval_data != -1:
            testenc = tokenizer("\n\n".join(testdata['text'][:args.num_eval_data]), return_tensors='pt')
        else:
            testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')

        # eval ppl
        if args.use_ppl_eval_for_kv_cache:
            from evaluation import ppl_eval_for_kv_cache
            ppl_eval_for_kv_cache(model, testenc, args.ppl_eval_for_kv_cache_context_size,
                                  args.ppl_eval_for_kv_cache_sample_size, args.ppl_eval_for_kv_cache_patch_size,
                                  main_device)
        else:
            from evaluation import ppl_eval
            ppl_eval(model, testenc, main_device)

        # eval tasks
        if args.tasks is not None:
            from evaluation import task_eval
            import os
            os.environ["TOKENIZERS_PARALLELISM"] = "false"
            task_eval(model, tokenizer, args.eval_batch_size, args.max_eval_batch_size, args.tasks, args.num_fewshot, args.apply_chat_template)  # batch_size: N|auto|auto:1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_dir",
                        help="Specify where the HuggingFace model is. This example support Llama, OPT models",
                        required=True)
    parser.add_argument("--dataset",
                        help="Dataset for calibration",
                        default="pileval",
                        choices=["pileval", "wikitext", "pileval_for_awq_benchmark", "wikitext_for_gptq_benchmark", "HuggingFaceH4/ultrachat_200k"])
    parser.add_argument("--device", help="Device for running the quantizer", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--multi_gpu", action='store_true')
    parser.add_argument("--data_type", help="Datatype of the model", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--seq_len", type=int, help="Sequence length of data", default=512)
    parser.add_argument("--skip_quantization", action='store_true')
    parser.add_argument("--skip_evaluation", action='store_true')

    parser.add_argument("--batch_size", help="Batch size for calibration.", type=int, default=1)
    parser.add_argument("--eval_batch_size",
                        type=str,
                        default=8,
                        metavar="auto|auto:N|N",
                        help="Batch size for evaluation. Acceptable values are 'auto', 'auto:N' or N, where N is an integer. Default 1.")
    parser.add_argument("--max_eval_batch_size",
                        type=int,
                        default=None,
                        metavar="N",
                        help="Maximal batch size to try with --batch_size auto.")
    parser.add_argument("--num_calib_data", help="Number of samples for calibration.", type=int, default=512)
    parser.add_argument("--num_eval_data", help="Number of samples for evaluation. The default value is -1, which means the entire dataset is used for evaluation.", type=int, default=-1)
    parser.add_argument("--num_fewshot", type=int, default=None, metavar="N", help="Number of examples in few-shot context")
    parser.add_argument("--output_dir", default="exported_model")
    parser.add_argument("--no_weight_matrix_merge", help="Whether to merge weight matrix when dump llm-specific quantized model", action='store_true')
    parser.add_argument("--tasks",
                        default=None,
                        type=str,
                        metavar="task1,task2",
                        help="Comma-separated list of task names or task groupings to evaluate on.")
    parser.add_argument("--apply_chat_template", action="store_true", help="Providing `--apply_chat_template` without an argument will apply the default chat template to the prompt.")
    parser.add_argument("--quant_scheme",
                        help="Supported quant_scheme in the script. \
                            If there is no suitable quantization strategy among the options, \
                            users can customize the quantization configuration according to their own needs. \
                            If None, the model will be quantized by float16",
                        default=None,
                        choices=[
                            "w_fp8_a_fp8", "w_int4_per_channel_sym", "w_uint4_per_group_asym", "w_int4_per_group_sym",
                            "w_uint4_a_bfloat16_per_group_asym", "w_int8_per_tensor_sym", "w_int8_per_group_sym", "w_uint8_per_group_asym", "w_int8_a_int8_per_tensor_sym",
                            "w_int8_a_int8_per_tensor_sym_dynamic", "w_uint8_a_uint8_per_tensor_asym", "w_fp8_a_fp8_o_fp8", "w_mx_fp8", "w_mx_fp8_a_mx_fp8", "w_int8_a_int8_per_token_dynamic",
                            "w_bfp16", "w_bfp16_a_bfp16", "w_mx6", "w_mx6_a_mx6", None
                        ])
    parser.add_argument("--finetune", help="simple finetune quantized model for limited quant_scheme w_xxx_per_group_xxx", action='store_true')
    parser.add_argument("--finetune_path", help="save path to store the finetuned model", default="./finetuned_model.pth", type=str)
    parser.add_argument("--finetune_epoch", default=5, type=int)
    parser.add_argument("--kv_cache_dtype", help="KV Cache dtype.", default=None, choices=["fp8", None])
    parser.add_argument("--pre_quantization_optimization",
                        help="Pre Quantization Optimization.",
                        choices=["rotation", "smoothquant"],
                        action='append',
                        default=[])
    parser.add_argument("--quant_algo",
                        help="Quantization Algorithms.",
                        default=None,
                        choices=["awq", "gptq", "autosmoothquant", None])

    parser.add_argument("--model_export",
                        help="Model export format",
                        default=None,
                        action="append",
                        choices=[None, "onnx", "vllm_adopted_safetensors", "quark_safetensors", "gguf"])

    parser.add_argument("--torch_compile", help="Model torch compile", action="store_true")

    parser.add_argument("--safetensors_model_reload", help="Safetensors model reload", action="store_true")
    parser.add_argument("--safetensors_model_dir", help="directory of safetensors model")

    parser.add_argument("--params_save", help="Model parameters save", action='store_true')
    parser.add_argument("--save_dir", help="Directory to save model parameters as safetensors or pth, in the case when --params_save is used.", default="model_params")

    parser.add_argument("--params_load", help="Model parameters load", action="store_true")
    parser.add_argument("--json_path", help="Specify the path of saved json file")
    parser.add_argument("--safetensors_path", help="Specify the path of saved safetensors file")

    parser.add_argument("--group_size", help="Group size for per_group quantization.", type=int, default=128)
    parser.add_argument("--use_ppl_eval_for_kv_cache", action="store_true")
    parser.add_argument("--ppl_eval_for_kv_cache_context_size",
                        type=int,
                        help="Context size used in PPL evaluation for KV cache.",
                        default=1024)
    parser.add_argument("--ppl_eval_for_kv_cache_sample_size",
                        type=int,
                        help="Sample size used in PPL evaluation for KV cache.",
                        default=512)
    parser.add_argument("--ppl_eval_for_kv_cache_patch_size",
                        type=int,
                        help="Patch size used in PPL evaluation for KV cache.",
                        default=None)
    parser.add_argument("--pack_method",
                        type=str,
                        help="Pack method for awq_export",
                        default="reorder",
                        choices=["order", "reorder"])

    args = parser.parse_args()

    main(args)
