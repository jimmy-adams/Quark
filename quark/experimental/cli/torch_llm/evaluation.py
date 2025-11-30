#
# Copyright (C) 2023 - 2025 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import argparse
import csv
import datetime
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer  # type: ignore[attr-defined]


def eval_model(
    args: argparse.Namespace,
    model: nn.Module,
    main_device: Any,
    save_metrics_to_csv: bool = False,
    output_dir: Path | str = "metrics_output_dir",
    multimodal: bool = False,
) -> None:
    testdata = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    tokenizer = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
        args.model_dir,
        trust_remote_code=True,
    )

    if args.num_eval_data != -1:
        testenc = tokenizer("\n\n".join(testdata["text"][: args.num_eval_data]), return_tensors="pt")
    else:
        testenc = tokenizer("\n\n".join(testdata["text"]), return_tensors="pt")

    metrics = []
    main_device = model.device

    # eval kv_cache ppl
    if args.use_ppl_eval_for_kv_cache:
        ppl_eval_for_kv_cache(
            model,
            testenc,
            args.ppl_eval_for_kv_cache_context_size,
            args.ppl_eval_for_kv_cache_sample_size,
            args.ppl_eval_for_kv_cache_patch_size,
            main_device,
        )
    # eval model ppl
    elif args.use_ppl_eval_model:
        ppl = ppl_eval(model, testenc, main_device)
        print(f"\n[INFO] Perplexity: {ppl.item()}")
        metrics.append(["Perplexity", ppl.cpu().numpy()])

    # save result into csv
    if save_metrics_to_csv and len(metrics) > 0:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        evaluation_metrics_path = Path(output_dir, "evaluation_metrics.csv").as_posix()
        with open(evaluation_metrics_path, mode="w", newline="") as file:
            writer = csv.writer(file)
            for metric in metrics:
                writer.writerow(metric)
        print(f"[INFO] Saved evaluation_metrics to {evaluation_metrics_path}.")


@torch.no_grad()
def ppl_eval(model: nn.Module, testenc: Any, dev: str, file_format: str = "hf_format") -> torch.Tensor:
    if file_format != "onnx_format":
        model.eval()
    # Set sequence length as 2048 for wikitext dataset evaluation
    seqlen_for_eval = 2048
    testenc = testenc.input_ids  # type: ignore[attr-defined]
    nsamples = testenc.numel() // seqlen_for_eval

    testenc = testenc.to(dev)
    nlls = []

    if file_format == "onnx_format":
        import onnxruntime_genai as og  # type: ignore[import-untyped]

        params = og.GeneratorParams(model)
        params.try_graph_capture_with_max_batch_size(1)
        search_options = {}
        search_options["max_length"] = seqlen_for_eval + 1
        params.set_search_options(**search_options)

    for i in tqdm(range(nsamples)):
        batch = testenc[:, (i * seqlen_for_eval) : ((i + 1) * seqlen_for_eval)].to(dev)
        if file_format == "onnx_format":
            # onnx model logits using oga
            generator = og.Generator(model, params)
            generator.append_tokens(batch.cpu().numpy())
            shift_logits = torch.tensor(generator.get_output("logits")[0][:-1]).to(dev)
        else:
            lm_logits = model(batch)["logits"]
            shift_logits = lm_logits[:, :-1, :].contiguous()

        # for some models like deepseek-r1 with mtp layer, the second dimension of shift_logits may longer than
        # seqlen_for_eval-1, so we need to change the batch_step_size of shift_labels to shift_logits.size(1)+1
        batch_step_size = shift_logits.size(1) + 1
        shift_labels = testenc[:, (i * batch_step_size) : ((i + 1) * batch_step_size)][:, 1:]
        loss_fct = torch.nn.CrossEntropyLoss()
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        neg_log_likelihood = loss.float() * seqlen_for_eval
        nlls.append(neg_log_likelihood)
    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * seqlen_for_eval))

    return ppl


# use_ppl_eval_for_kv_cache
def update_model_kwargs_for_generation(
    outputs: Any,
    model_kwargs: dict[str, Any],
    is_encoder_decoder: bool = False,
) -> dict[str, Any]:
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
                [attention_mask, attention_mask.new_ones((attention_mask.shape[0], 1))], dim=-1
            )

    return model_kwargs


@torch.no_grad()
def get_cumulative_logprob(model: Any, input_tokens: torch.Tensor, future_context: list[int], dev: str) -> float:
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
    model_kwargs: dict[str, Any] = {
        "use_cache": True,
        "attention_mask": torch.ones(input_tokens.shape, dtype=int).to(dev),
    }

    cumulative_logpro: float = 0
    for next_token in future_context:
        model_inputs = model.prepare_inputs_for_generation(input_tokens, **model_kwargs)  # type: ignore[attr-defined]
        outputs = model(  # type: ignore[operator]
            **model_inputs,
            return_dict=True,
            output_hidden_states=True,
        )

        # get the output of the last decoder layer
        hidden_states = outputs.hidden_states[-1].clone().detach()

        # get logits
        selected_token_indices = torch.Tensor([(model_inputs["input_ids"].numel() - 1)]).to(int).to(dev)
        logits = model.lm_head(hidden_states[0, :, :].index_select(0, selected_token_indices))  # type: ignore[attr-defined]
        logprobs = torch.log_softmax(logits, dim=-1, dtype=torch.float)

        # get the specific token's logprob and accumulate
        cumulative_logpro += logprobs[0, next_token]

        # update for next step
        input_tokens = torch.cat(
            (
                input_tokens,
                torch.tensor(
                    [
                        [
                            next_token,
                        ],
                    ]
                ).to(dev),
            ),
            dim=-1,
        )
        model_kwargs = update_model_kwargs_for_generation(
            outputs,
            model_kwargs,
            is_encoder_decoder=model.config.is_encoder_decoder,  # type: ignore[attr-defined]
        )
    return cumulative_logpro


@torch.no_grad()
def ppl_eval_for_kv_cache(
    model: nn.Module, testenc: torch.Tensor, context_size: int, sample_size: int, patch_size: int, dev: str
) -> None:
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
    print(
        f"Starting generation @ {starting_time} "
        f"will try to process {n_patches} patch(es), "
        f"generating {n_samples} tokens in each patch "
        f"from the initial context of {context_size} tokens."
    )
    for idx in range(n_patches):
        context = my_enc[:, idx * n_samples : idx * n_samples + context_size]
        upper_boundary = min((idx + 1) * n_samples + context_size, my_enc.numel())
        future_context = my_enc[0, idx * n_samples + context_size : upper_boundary].tolist()

        logprobs = get_cumulative_logprob(model=model, input_tokens=context, future_context=future_context, dev=dev)

        ppl -= logprobs
        num_tokens_generated += len(future_context)

        print(
            f"Iteration {idx + 1} of {n_patches} Intermediate "
            "Estimates:\n"
            f"\tCross-entropy_intermediate={ppl / num_tokens_generated}\n"
            f"\tPerplexity_intermediate={math.exp(ppl / num_tokens_generated)}"
        )

    ending_time = datetime.datetime.now()
    print(
        f"Done @ {ending_time} after processing for "
        f"{ending_time - starting_time} generated {num_tokens_generated} tokens."
    )
    print(
        f"Integral Cross-Entropy={ppl} Average Cross-Entropy="
        f"{ppl / num_tokens_generated} PPL={math.exp(ppl / num_tokens_generated)}"
    )
