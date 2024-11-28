#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import sys
import os
from evaluation import ppl_eval, ppl_eval_for_kv_cache
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from typing import Optional, Type
from lm_eval import utils
from lm_eval.__main__ import cli_evaluate, parse_eval_args, setup_parser
from lm_eval.api.model import T
from lm_eval.models.huggingface import HFLM
from llm_utils.model_preparation import get_model, get_model_type, get_tokenizer
import datasets
from datasets import load_dataset
from torch import nn as nn
from transformers import AutoTokenizer, tokenization_utils_base
import csv

def prepare_model(model_dir: str, safetensors_model_dir: str, seq_len: int, device: str, multi_gpu: bool) -> tuple[nn.Module, AutoTokenizer, tokenization_utils_base.BatchEncoding]:
    model, model_dtype = get_model(model_dir, device=device, multi_gpu=multi_gpu)
    model_type = get_model_type(model)

    if safetensors_model_dir is not None:
        from quark.torch import import_model_info
        model_obj = import_model_info(model, model_info_dir=safetensors_model_dir)
    else:
        model_obj = model

    testdata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')
    tokenizer = get_tokenizer(model_dir, max_seq_len=seq_len, model_type=model_type)

    if args.num_eval_data != -1:
        testenc = tokenizer("\n\n".join(testdata['text'][:args.num_eval_data]), return_tensors='pt')
    else:
        testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')
    return model_obj, tokenizer, testenc


def create_from_arg_obj(
    cls: Type[T], arg_dict: dict, additional_config: Optional[dict] = None
) -> T:
    """Overrides the HFLM.create_from_arg_obj"""

    model_dir = arg_dict.pop("pretrained", None)
    safetensors_model_dir = arg_dict.pop("safetensors_model_dir", None)
    device = arg_dict.pop("device", None)

    model, model_dtype = get_model(model_dir, device=device)

    if safetensors_model_dir is not None:
        from quark.torch import import_model_info
        model_obj = import_model_info(model, model_info_dir=safetensors_model_dir)
    else:
        model_obj = model

    model_obj = cls(model_obj)

    return model_obj


def setup_parser_with_modelopt_args():
    """
    Args: The following are the key args in `lm-evaluation-harness`, please refer to https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/__main__.py#L65 for full args,
        --model (`str`): Name of model. Default `hf`.
        --tasks ('str'): List of task names or task groupings to evaluate on. Can be in comma-separated format `task1,task2`, and defalut to be None.
        --model_args (`str`): Comma separated string arguments for model, e.g. `pretrained=EleutherAI/pythia-160m,dtype=float32`.
        --num_fewshot (`int`): Number of examples in few-shot context. Default to be None.
        --batch_size ('str'): Acceptable values are 'auto', 'auto:N' or N, where N is an integer. Default 1.
        --max_batch_size (`int`): Maximal batch size to try with --batch_size auto. Defalut None.
        --device (`str`): Device to use (e.g. cuda, cuda:0, cpu). Default None.
        --output_path (`str`): The path to the output file where the result metrics will be saved. If the path is a directory and log_samples is true, the results will be saved in the directory. Else the parent directory will be used. Default None.
        --limit (`float`): Limit the number of examples per task. Default None.
        --use_cache (`str`): A path to a sqlite db file for caching model responses. `None` if not caching. Default None.
        --cache_requests: Speed up evaluation by caching the building of dataset requests. `None` if not caching. Choices ["true", "refresh", "delete"]. Default None.
        --apply_chat_template (`str`): If True, apply chat template to the prompt. Default False.
    """

    parser = setup_parser()

    # additional args in Quark
    parser.add_argument("--seq_len", type=int, help="Sequence length of data", default=512)
    parser.add_argument("--multi_gpu", action='store_true')
    parser.add_argument("--safetensors_model_dir", type=str, help="Evaluate exported quantized model", default=None)
    parser.add_argument("--ppl", action="store_true")
    parser.add_argument("--use_ppl_eval_for_kv_cache", action="store_true")
    parser.add_argument("--use_ppl_eval_for_kv_cache_context_size", type=int, help="Context size used in PPL evaluation for KV cache.", default=1024)
    parser.add_argument("--use_ppl_eval_for_kv_cache_sample_size", type=int, help="Sample size used in PPL evaluation for KV cache.", default=512)
    parser.add_argument("--use_ppl_eval_for_kv_cache_patch_size", type=int, help="Patch size used in PPL evaluation for KV cache.", default=None)
    parser.add_argument("--num_eval_data", help="Number of samples for evaluation. The default value is -1, which means the entire dataset is used for evaluation.", type=int, default=-1)
    parser.add_argument("--save_metrics_to_csv", action="store_true")
    parser.add_argument("--metrics_output_dir", default="metrics_output_dir", type=str, help="Output path of csv with metrics.")

    return parser


if __name__ == "__main__":
    parser = setup_parser_with_modelopt_args()
    args = parse_eval_args(parser)
    model_args = utils.simple_parse_args_string(args.model_args)

    if args.trust_remote_code:
        datasets.config.HF_DATASETS_TRUST_REMOTE_CODE = True
        model_args["trust_remote_code"] = True
        args.trust_remote_code = None

    args.model_args = model_args

    # PPL
    if args.ppl or args.use_ppl_eval_for_kv_cache:
        model_obj, tokenizer, testenc = prepare_model(model_args['pretrained'], args.safetensors_model_dir, args.seq_len, args.device, args.multi_gpu)

        metrics = []
        # eval model ppl
        if args.ppl:
            ppl = ppl_eval(model_obj, testenc, args.device)
            print("\n[INFO] Perplexity: {}".format(ppl.item()))
            metrics.append(['Perplexity', ppl.cpu().numpy()])
        elif args.use_ppl_eval_for_kv_cache:
            ppl_eval_for_kv_cache(model_obj, testenc, args.use_ppl_eval_for_kv_cache_context_size, args.use_ppl_eval_for_kv_cache_sample_size, args.use_ppl_eval_for_kv_cache_patch_size, args.device)

    # TASKS
    if args.tasks is not None:
        HFLM.create_from_arg_obj = classmethod(create_from_arg_obj)
        model_args.update(
            {
                "safetensors_model_dir": args.safetensors_model_dir,
                "device": args.device,

            })
        cli_evaluate(args)

    # save result into csv
    if args.save_metrics_to_csv:
        Path(args.metrics_output_dir).mkdir(parents=True, exist_ok=True)
        evaluation_metrics_path = Path(args.metrics_output_dir, 'evaluation_metrics.csv').as_posix()
        with open(evaluation_metrics_path, mode='w', newline='') as file:
            writer = csv.writer(file)
            for metric in metrics:
                writer.writerow(metric)
        print(f"[INFO] Saved evaluation_metrics to {evaluation_metrics_path}.")
