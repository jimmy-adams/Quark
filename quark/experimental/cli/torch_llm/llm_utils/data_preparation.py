#
# Copyright (C) 2023 - 2025 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

from typing import Any

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoProcessor, AutoTokenizer, PreTrainedTokenizer


def get_pileval(
    tokenizer: PreTrainedTokenizer, nsamples: int, seqlen: int, device: str | None, seed: int = 0
) -> DataLoader[torch.Tensor]:
    dataset = load_dataset("mit-han-lab/pile-val-backup", split="validation").shuffle(seed=seed)

    samples = []
    n_run = 0
    for data in dataset:
        line_encoded = tokenizer.encode(data["text"].strip())
        if 0 < len(line_encoded) <= seqlen:
            sample = torch.tensor([line_encoded], device=device)
            samples.append(sample)
            n_run += 1
        if n_run == nsamples:
            break

    # Concatenate all samples and split according to block size
    cat_samples = torch.cat(samples, dim=1)
    n_split = cat_samples.shape[1] // seqlen

    # Create training dataset by splitting concatenated samples
    train_dataset = [cat_samples[:, i * seqlen : (i + 1) * seqlen] for i in range(n_split)]

    # Create batched samples
    batch_inps = torch.cat(train_dataset, dim=0)

    return batch_inps


def get_wikitext2(
    tokenizer: PreTrainedTokenizer, nsamples: int, seqlen: int, device: str | None, seed: int = 0
) -> DataLoader[torch.Tensor]:
    traindata = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    trainenc = tokenizer("\n\n".join(traindata["text"]), return_tensors="pt")
    trainenc = trainenc.to(device)

    import random

    random.seed(seed)
    torch.random.manual_seed(seed)

    traindataset = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        attention_mask = torch.ones_like(inp)
        traindataset.append({"input_ids": inp, "attention_mask": attention_mask})
    batch_inps = torch.cat([sample["input_ids"] for sample in traindataset], dim=0)
    return batch_inps


def get_calib_dataloader_for_benchmark(
    dataset_name: str = "pileval_for_awq_benchmark",
    tokenizer: AutoTokenizer = None,
    batch_size: int = 1,
    num_calib_data: int = 128,
    seqlen: int = 2048,
    device: str = "cpu",
) -> DataLoader[torch.Tensor]:
    if dataset_name == "pileval_for_awq_benchmark":
        samples = get_pileval(tokenizer, num_calib_data, seqlen, device, seed=42)
        if batch_size != len(samples):
            print(
                f"[INFO-Warning] For AWQ benchmark, batch_size should be {len(samples)}. Changing batch_size to {len(samples)}."
            )
            batch_size = len(samples)
    elif dataset_name == "wikitext_for_gptq_benchmark":
        samples = get_wikitext2(tokenizer, num_calib_data, seqlen, device)
    else:
        raise NotImplementedError

    calib_dataloader: DataLoader[list[dict[str, torch.Tensor]]] = DataLoader(
        samples, batch_size=batch_size, shuffle=False, drop_last=True
    )  # type: ignore

    return calib_dataloader


def get_calib_dataloader_to_tensor(
    dataset_name: str = "cnn_dailymail",
    tokenizer: AutoTokenizer = None,
    batch_size: int = 1,
    num_calib_data: int = 512,
    seqlen: int = 512,
    shuffle: bool = False,
    device: str | None = None,
) -> DataLoader[torch.Tensor]:
    if dataset_name == "pileval":
        dataset = load_dataset("mit-han-lab/pile-val-backup", split="validation")
        text_data = dataset["text"][:num_calib_data]
    elif dataset_name == "cnn_dailymail":
        dataset = load_dataset("cnn_dailymail", name="3.0.0", split="train")
        text_data = dataset["article"][:num_calib_data]
    elif dataset_name == "wikitext":
        dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        text_data = dataset["text"][:num_calib_data]
    else:
        raise NotImplementedError

    batch_encoded = tokenizer(text_data, return_tensors="pt", padding=True, truncation=True, max_length=seqlen)
    if device:
        batch_encoded = batch_encoded.to(device)
    batch_encoded = batch_encoded["input_ids"]

    calib_dataloader = DataLoader(batch_encoded, batch_size=batch_size, shuffle=shuffle, drop_last=True)

    return calib_dataloader


def get_ultrachat(
    dataset_name: str = "HuggingFaceH4/ultrachat_200k",
    tokenizer: AutoTokenizer = None,
    batch_size: int = 1,
    num_calib_data: int = 512,
    seqlen: int = 512,
    device: str | None = None,
) -> DataLoader[list[dict[str, torch.Tensor]]]:
    MAX_SEQUENCE_LENGTH = seqlen

    ds = load_dataset(dataset_name, split="train_sft")
    ds = ds.shuffle(seed=42).select(range(num_calib_data))

    def preprocess(example):
        return {
            "text": tokenizer.apply_chat_template(
                example["messages"],
                tokenize=False,
            )
        }

    ds = ds.map(preprocess)

    def tokenize(sample):
        return tokenizer(
            sample["text"],
            padding=False,
            max_length=MAX_SEQUENCE_LENGTH,
            truncation=True,
            add_special_tokens=False,
        )

    ds = ds.map(tokenize, remove_columns=ds.column_names)

    traindataset = []
    for i in range(len(ds["input_ids"])):
        inp = torch.tensor([ds["input_ids"][i]], device=device)
        attention_mask = torch.tensor([ds["attention_mask"][i]], device=device)
        traindataset.append({"input_ids": inp, "attention_mask": attention_mask})

    calib_dataloader: DataLoader[list[dict[str, torch.Tensor]]] = DataLoader(
        traindataset, batch_size=None, shuffle=False
    )  # type: ignore
    return calib_dataloader


def get_calib_dataloader(
    dataset_name: str, processor: AutoProcessor = None, **kwargs: Any
) -> DataLoader[torch.Tensor] | DataLoader[list[dict[str, torch.Tensor]]] | DataLoader[dict[str, torch.Tensor]]:
    if dataset_name in ["pileval", "cnn_dailymail", "wikitext"]:
        return get_calib_dataloader_to_tensor(dataset_name, **kwargs)
    elif dataset_name in ["pileval_for_awq_benchmark", "wikitext_for_gptq_benchmark"]:
        return get_calib_dataloader_for_benchmark(dataset_name, **kwargs)
    elif "ultrachat" in dataset_name:
        return get_ultrachat(dataset_name, **kwargs)
    else:
        raise NotImplementedError


def get_dataset(path, subset, tokenizer, seqlen):
    if path in ["wikitext"]:
        text = load_dataset(path=path, name="wikitext-2-raw-v1", split=subset)
        strtext = "\n\n".join(text["text"])
    elif path in ["shibing624/AdvertiseGen"]:
        text = load_dataset(path=path, split=subset)
        strtext = "\n\n".join(
            str(i[0]) + str(i[1]) for i in list(zip(list(text["content"]), list(text["summary"]), strict=False))
        )
    tokenized_text = tokenizer(strtext, return_tensors="pt")
    tokenized_text_len = tokenized_text.input_ids.shape[1]

    sample = []
    for i in range(0, tokenized_text_len - seqlen - 1, seqlen):
        sample.append(tokenized_text.input_ids[:, i : i + seqlen])
    sample = torch.dstack(sample).squeeze(0).permute(1, 0)

    dataset = TensorDataset(sample)
    return dataset
