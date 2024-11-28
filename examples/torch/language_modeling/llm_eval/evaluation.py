#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import os
import csv
import torch
import torch.nn as nn
from tqdm import tqdm
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Dict, Any, Union
import datetime
import math
import argparse
from datasets import load_dataset


def eval_model(args: argparse.Namespace, model: nn.Module, main_device, save_metrics_to_csv: bool = False, output_dir: Union[Path, str] = 'metrics_output_dir', multimodal: bool = False):
    testdata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True,)

    if args.num_eval_data != -1:
        testenc = tokenizer("\n\n".join(testdata['text'][:args.num_eval_data]), return_tensors='pt')
    else:
        testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')

    metrics = []

    # eval kv_cache ppl
    if args.use_ppl_eval_for_kv_cache:
        ppl_eval_for_kv_cache(model, testenc, args.ppl_eval_for_kv_cache_context_size,
                              args.ppl_eval_for_kv_cache_sample_size, args.ppl_eval_for_kv_cache_patch_size,
                              main_device)
    # eval model ppl
    else:
        ppl = ppl_eval(model, testenc, main_device)
        print("\n[INFO] Perplexity: {}".format(ppl.item()))
        metrics.append(['Perplexity', ppl.cpu().numpy()])

    # eval tasks
    if args.tasks is not None:
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        task_eval(model, tokenizer, args.eval_batch_size, args.max_eval_batch_size, args.tasks, args.num_fewshot, args.apply_chat_template, device=main_device, multimodal=multimodal)  # batch_size: N|auto|auto:1

    # save result into csv
    if save_metrics_to_csv:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        evaluation_metrics_path = Path(output_dir, 'evaluation_metrics.csv').as_posix()
        with open(evaluation_metrics_path, mode='w', newline='') as file:
            writer = csv.writer(file)
            for metric in metrics:
                writer.writerow(metric)
        print(f"[INFO] Saved evaluation_metrics to {evaluation_metrics_path}.")


@torch.no_grad()
def ppl_eval(model: nn.Module, testenc: AutoTokenizer, dev: str) -> None:
    model.eval()
    # Set sequence length as 2048 for wikitext dataset evaluation
    seqlen_for_eval = 2048
    testenc = testenc.input_ids
    nsamples = testenc.numel() // seqlen_for_eval

    testenc = testenc.to(dev)
    nlls = []
    for i in tqdm(range(nsamples)):
        batch = testenc[:, (i * seqlen_for_eval):((i + 1) * seqlen_for_eval)].to(dev)
        lm_logits = model(batch)['logits']
        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_labels = testenc[:, (i * seqlen_for_eval):((i + 1) * seqlen_for_eval)][:, 1:]
        loss_fct = torch.nn.CrossEntropyLoss()
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        neg_log_likelihood = loss.float() * seqlen_for_eval
        nlls.append(neg_log_likelihood)
    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * seqlen_for_eval))
    return ppl

@torch.no_grad()
def task_eval(model, tokenizer, batch_size, max_batch_size, tasks, num_fewshot, apply_chat_template, device="cuda", multimodal=False):
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    from lm_eval.models.hf_vlms import HFMultimodalLM
    from lm_eval.tasks import TaskManager
    from lm_eval import utils
    from lm_eval.utils import make_table
    import os

    task_manager = TaskManager("INFO", include_path=None)
    if tasks == "list":
        print(task_manager.list_all_tasks())
        sys.exit()
    elif tasks == "list_groups":
        print(task_manager.list_all_tasks(list_subtasks=False, list_tags=False))
        sys.exit()
    elif tasks == "list_tags":
        print(task_manager.list_all_tasks(list_groups=False, list_subtasks=False))
        sys.exit()
    elif tasks == "list_subtasks":
        print(task_manager.list_all_tasks(list_groups=False, list_tags=False))
        sys.exit()
    else:
        if os.path.isdir(tasks):
            import glob

            task_names = []
            yaml_path = os.path.join(tasks, "*.yaml")
            for yaml_file in glob.glob(yaml_path):
                config = utils.load_yaml_config(yaml_file)
                task_names.append(config)
        else:
            task_list = tasks.split(",")
            task_names = task_manager.match_tasks(task_list)
            for task in [task for task in task_list if task not in task_names]:
                if os.path.isfile(task):
                    config = utils.load_yaml_config(task)
                    task_names.append(config)
            task_missing = [
                task for task in task_list if task not in task_names and "*" not in task
            ]  # we don't want errors if a wildcard ("*") task name was used

            if task_missing:
                missing = ", ".join(task_missing)
                eval_logger = utils.eval_logger
                eval_logger.error(
                    f"Tasks were not found: {missing}\n"
                    f"{utils.SPACING}Try `lm-eval --tasks list` for list of available tasks",
                )
                raise ValueError(
                    f"Tasks not found: {missing}. Try `lm-eval --tasks {{list_groups,list_subtasks,list_tags,list}}` to list out all available names for task groupings; only (sub)tasks; tags; or all of the above, or pass '--verbosity DEBUG' to troubleshoot task registration issues."
                )
    print(f"Selected Tasks: {task_names}")

    if multimodal:
        hflm = HFMultimodalLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size)
    else:
        hflm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size)
    results = lm_eval.simple_evaluate(hflm, tasks=task_names, device=device, batch_size=batch_size, num_fewshot=num_fewshot, apply_chat_template=apply_chat_template)
    print(make_table(results))
    if "groups" in results:
        print(make_table(results, "groups"))

# ppl_for_kv_cache
def update_model_kwargs_for_generation(
    outputs,
    model_kwargs: Dict[str, Any],
    is_encoder_decoder: bool = False,
) -> Dict[str, Any]:
    """
    Update model arguments for next generation.
    """
    # update past_key_values
    for key in ["past_key_values", "mems", "past_buckets_states"]:
        if key in outputs:
            model_kwargs["past_key_values"] = outputs[key]

    if "state" in outputs:
        model_kwargs["state"] = outputs.state

    if not is_encoder_decoder:
        # update attention mask
        if "attention_mask" in model_kwargs:
            attention_mask = model_kwargs["attention_mask"]
            model_kwargs["attention_mask"] = torch.cat(
                [attention_mask, attention_mask.new_ones((attention_mask.shape[0], 1))], dim=-1)

    return model_kwargs


@torch.no_grad()
def get_cumulative_logprob(model: AutoModelForCausalLM, input_tokens: torch.Tensor, future_context: list,
                           dev: str) -> float:
    """
    Calculate the cumulative logprob of the given future context.
    Parameters:
        model : AutoModelForCausalLM
        input_tokens : torch.Tensor
        future_context : list
            A list of token IDs, typically adjacent to the input token. Used for calculating cumulative log probabilities.
        dev : str
            The compute device.
    Returns:
        float
            The cumulative log probabilities of input_tokens and future_context.
    """
    # init
    input_tokens = input_tokens.to(dev)
    model_kwargs = {
        'use_cache': True,
        'attention_mask': torch.ones(input_tokens.shape, dtype=int).to(dev),
    }

    cumulative_logpro = 0
    for next_token in future_context:
        model_inputs = model.prepare_inputs_for_generation(input_tokens, **model_kwargs)
        outputs = model(
            **model_inputs,
            return_dict=True,
            output_hidden_states=True,
        )

        # get the output of the last decoder layer
        hidden_states = outputs.hidden_states[-1].clone().detach()

        # get logits
        selected_token_indices = torch.Tensor([(model_inputs['input_ids'].numel() - 1)]).to(int).to(dev)
        logits = model.lm_head(hidden_states[0, :, :].index_select(0, selected_token_indices))
        logprobs = torch.log_softmax(logits, dim=-1, dtype=torch.float)

        # get the specific token's logprob and accumulate
        cumulative_logpro += logprobs[0, next_token]

        # update for next step
        input_tokens = torch.cat((input_tokens, torch.tensor([
            [
                next_token,
            ],
        ]).to(dev)), dim=-1)
        model_kwargs = update_model_kwargs_for_generation(outputs,
                                                          model_kwargs,
                                                          is_encoder_decoder=model.config.is_encoder_decoder)
    return cumulative_logpro.item()


@torch.no_grad()
def ppl_eval_for_kv_cache(model: nn.Module, testenc: torch.Tensor, context_size: int, sample_size: int, patch_size: int,
                          dev: str) -> None:
    """
    A perplexity-computing test for the KV cache system.
    Parameters:
        model : nn.Module
        testenc : torch.Tensor
            The input token IDs.
        context_size : int
            The size of the context used for generation.
        sample_size : int
            The number of the output generated by the given context size. This his variable also \
            defines the size of the individual patch.
        patch_size : int
            The size of patches, if specified, will determine the number of patches. If not, \
            the number of patches will be determined by sample_size and the number of input tokens.
        dev : str
    Returns:
        None
    """
    print(f"Initializing @ {datetime.datetime.now()}")

    # Prepare parameters
    my_enc = testenc.input_ids
    n_samples = sample_size
    n_patches = math.ceil((my_enc.numel() - context_size - 1) / n_samples)
    if patch_size is not None:
        n_patches = patch_size

    ppl = 0.0
    num_tokens_generated = 0
    starting_time = datetime.datetime.now()
    print(f'Starting generation @ {starting_time} '
          f'will try to process {n_patches} patch(es), '
          f'generating {n_samples} tokens in each patch '
          f'from the initial context of {context_size} tokens.')
    for idx in range(n_patches):
        context = my_enc[:, idx * n_samples:idx * n_samples + context_size]
        upper_boundary = min((idx + 1) * n_samples + context_size, my_enc.numel())
        future_context = my_enc[0, idx * n_samples + context_size:upper_boundary].tolist()

        logprobs = get_cumulative_logprob(model=model, input_tokens=context, future_context=future_context, dev=dev)

        ppl -= logprobs
        num_tokens_generated += len(future_context)

        print(f'Iteration {idx+1} of {n_patches} Intermediate '
              'Estimates:\n'
              f'\tCross-entropy_intermediate={ppl/num_tokens_generated}\n'
              f'\tPerplexity_intermediate={math.exp(ppl/num_tokens_generated)}')

    ending_time = datetime.datetime.now()
    print(f'Done @ {ending_time} after processing for '
          f'{ending_time-starting_time} generated {num_tokens_generated} tokens.')
    print(f'Integral Cross-Entropy={ppl} Average Cross-Entropy='
          f'{ppl/num_tokens_generated} PPL={math.exp(ppl/num_tokens_generated)}')
