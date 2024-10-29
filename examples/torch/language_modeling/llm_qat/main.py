#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_eval.evaluation import task_eval
from llm_utils.data_preparation import get_loader
from util.api import weight_only_quantize, full_finetune

def run(args):
    output_dir = Path(args.output_dir)
    if not output_dir.exists():
        output_dir.mkdir()

    print("\n[EXAMPLE-INFO]: Loading Model and Tokenizer... ")
    torch_dtype = "auto" if args.skip_finetune else torch.bfloat16
    model_kwargs = {"device_map": "auto", "torch_dtype": torch_dtype, "trust_remote_code": args.model_trust_remote_code}
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    tokenizer_kwargs = {"trust_remote_code": args.model_trust_remote_code}
    tokenizer = AutoTokenizer.from_pretrained(args.model, **tokenizer_kwargs)

    if not args.skip_quantization:
        print("\n[EXAMPLE-INFO]: Quantizing... ")
        calib_loader = get_loader('wikitext', 'wikitext-2-raw-v1', 'test', tokenizer, seqlen=2048, num_batch=1)
        weight_only_quantize(model, calib_loader, args.quant_scheme)

        if args.quant_resume:
            model_state_file = os.path.join(output_dir, 'best.pth')
            state = torch.load(model_state_file, weights_only=True, map_location="cuda")
            model.load_state_dict(state['state_dict'])
            print(f"\n[EXAMPLE-INFO]: ReLoaded checkpoint from {model_state_file}")

    if not args.skip_finetune:
        print("\n[EXAMPLE-INFO]: Fine-Tuning... ")
        ft_loader = get_loader(args.finetune_dataset, args.finetune_datasubset, 'train', tokenizer,
                               seqlen=args.finetune_seqlen,
                               num_batch=args.finetune_iter,
                               batch_size=args.finetune_batchsize,
                               shuffle=True)
        optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=args.finetune_lr)
        epoch = args.finetune_epoch

        full_finetune(model, tokenizer, ft_loader, optimizer, epoch, output_dir)

    if not args.skip_evaluation:
        dtype = args.quant_scheme if not args.skip_quantization else str(next(model.parameters()).dtype)
        print(f"\n[EXAMPLE-INFO]: Evaluating ({dtype})... ")
        num_fewshot, apply_chat_template = None, False
        task_eval(model, tokenizer,
                  args.eval_batch_size, args.max_eval_batch_size, args.eval_task,
                  num_fewshot, apply_chat_template)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument("--model",
                        help="Specify where the HuggingFace model is.",
                        default="THUDM/chatglm3-6b")
    parser.add_argument("--model_trust_remote_code", action='store_true')
    parser.add_argument('--output_dir', type=str, default='checkpoint')
    parser.add_argument("--skip_quantization", action='store_true')
    parser.add_argument("--skip_evaluation", action='store_true')
    parser.add_argument("--skip_finetune", action='store_true')
    parser.add_argument('--quant_resume', action='store_true')
    parser.add_argument("--quant_scheme",
                        help="Supported quant_scheme in the script. \
                            If there is no suitable quantization strategy among the options, \
                            users can customize the quantization configuration according to their own needs. \
                            If None, the model will be quantized by float16",
                        default="w_int4_g128_sym",
                        choices=[
                            "w_uint4_g128_asym", "w_int4_g128_sym",
                        ])
    parser.add_argument('--eval_task', type=str, default='wikitext', choices=["wikitext", "openllm"])
    parser.add_argument("--eval_batch_size",
                        type=str,
                        default=1,
                        metavar="auto|auto:N|N",
                        help="Batch size for evaluation. Acceptable values are 'auto', 'auto:N' or N, where N is an integer. Default 1.")
    parser.add_argument("--max_eval_batch_size",
                        type=int,
                        default=None,
                        metavar="N",
                        help="Maximal batch size to try with --batch_size auto.")
    parser.add_argument('--finetune_dataset', type=str, default='shibing624/AdvertiseGen')
    parser.add_argument('--finetune_datasubset', type=str, default='default')
    parser.add_argument('--finetune_epoch', type=int, default=3)
    parser.add_argument('--finetune_lr', type=float, default=1e-5)
    parser.add_argument('--finetune_iter', type=int, default=100)
    parser.add_argument('--finetune_seqlen', type=int, default=128)
    parser.add_argument('--finetune_batchsize', type=int, default=32)
    args = parser.parse_args()

    run(args)

    msg = '\n'.join([f'{k:<26}: {v}' for k, v in vars(args).items()])
    print(f"\n{msg}")
