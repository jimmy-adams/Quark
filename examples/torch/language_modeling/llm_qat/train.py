#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from datasets import load_dataset
from tqdm import tqdm
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

class CustomDataset(TensorDataset):
    def __init__(self, tensors):
        super().__init__(tensors)

    def __getitem__(self, idx):
        return (self.tensors[0][idx].cuda())

def _get_data(tokenizer, seqlen):
    sample = []
    text = load_dataset('wikitext', 'wikitext-2-raw-v1', split='train')
    tokenized_text = tokenizer("\n\n".join(text['text']), return_tensors='pt')
    tokenized_text_len = tokenized_text.input_ids.shape[1]
    for i in range(0, tokenized_text_len - seqlen - 1, seqlen):
        sample.append(tokenized_text.input_ids[:, i : i + seqlen])
    sample = torch.dstack(sample).squeeze(0).permute(1, 0)
    dataset = CustomDataset(sample)
    return dataset

def _get_loader(tokenizer, seqlen=128, batch_size=32, shuffle=True):
    dt = _get_data(tokenizer, seqlen)
    dt_loader = DataLoader(dt, batch_size=batch_size, shuffle=shuffle)
    return dt_loader


def simple_finetune_quantized_model(args, model, tokenizer, save_path):
    from llm_eval.evaluation import ppl_eval
    main_device = next(model.parameters()).device
    testdata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')
    testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')
    best_ppl = ppl_eval(model, testenc, main_device)
    print(f"\n[INFO]: Test PPL@WIKI2 before finetuning: {best_ppl:.4f}")

    ft_loader = _get_loader(tokenizer)

    nepoch = args.finetune_epoch
    for i in range(nepoch):
        print(f"\n[INFO]: Finetuning Epoch {i+1}/{nepoch} ...")
        simple_finetune_one_epoch(model, ft_loader, main_device)
        ppl = ppl_eval(model, testenc, main_device)
        print(f"\n[INFO]: Test PPL@WIKI2 of Epoch {i+1}/{nepoch}: {ppl:.4f}")
        if best_ppl > ppl:
            best_ppl = ppl
            torch.save({"model": model.state_dict(), "ppl": ppl, "epoch": nepoch}, save_path)
    print(f"\n[INFO]: Save model (ppl@wiki2 {best_ppl:.4f}) to {save_path}")
    return


def simple_finetune_one_epoch(model, loader, main_device):
    model.train()
    model_parameters = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = torch.optim.AdamW(model_parameters, lr=1e-5)
    for sample in tqdm(loader):
        output = model(sample).logits.to(main_device)
        shift_logits = output[:, :-1, :].contiguous()
        shift_labels = sample[:, 1:].to(main_device)
        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1))
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    return
