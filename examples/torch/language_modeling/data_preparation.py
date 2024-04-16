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

from __future__ import annotations
import os
import torch
from torch.utils.data import DataLoader
import logging
from typing import Any, List, Optional, Dict, Tuple
from datasets import load_dataset
from dataclasses import dataclass, replace
from transformers import PreTrainedTokenizer, AutoTokenizer


@dataclass
class CalibDataDesc:
    nsamples: int
    seqlen: int
    dataset_name: Optional[str] = None
    data_path: Optional[str] = None
    seed: int = 0

    @property
    def abs_data_path(self) -> str:
        assert self.data_path
        return os.path.abspath(self.data_path)

    def update(self, attr: Dict[str, Any]) -> CalibDataDesc:
        return replace(self, **attr)


CalibDataSetType = List[Dict[str, torch.Tensor]]


def get_pileval(tokenizer: PreTrainedTokenizer, nsamples: int, seed: int, seqlen: int, device) -> CalibDataSetType:

    dataset = load_dataset("mit-han-lab/pile-val-backup", split="validation")
    dataset = dataset.shuffle(seed=seed)
    samples = []
    n_run = 0
    for data in dataset:
        line = data["text"]
        line = line.strip()
        line_encoded = tokenizer.encode(line)
        if len(line_encoded) > 512:
            continue
        sample = torch.tensor([line_encoded])
        if sample.numel() == 0:
            continue
        sample = sample.to(device)
        samples.append(sample)
        n_run += 1
        if n_run == nsamples:
            break
    # now concatenate all samples and split according to block size
    cat_samples = torch.cat(samples, dim=1)
    n_split = cat_samples.shape[1] // seqlen
    logging.debug(f" * Split into {n_split} blocks")
    traindataset = []
    for i in range(n_split):
        traindataset.append({"input_ids": cat_samples[:, i * seqlen:(i + 1) * seqlen]})
    return traindataset
    # return [cat_samples[:, i*seqlen:(i+1)*seqlen] for i in range(n_split)]


def get_wikitext2(tokenizer: PreTrainedTokenizer, nsamples: int, seed: int, seqlen: int,
                  device) -> Tuple[CalibDataSetType, Any]:

    traindata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='train')
    testdata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')
    trainenc = tokenizer("\n\n".join(traindata['text']), return_tensors='pt')
    testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')
    trainenc = trainenc.to(device)
    testenc = testenc.to(device)

    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.random.manual_seed(seed)

    traindataset = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        attention_mask = torch.ones_like(inp)
        traindataset.append({'input_ids': inp, 'attention_mask': attention_mask})
    return traindataset, testenc


def get_calib_samples(data_desc: CalibDataDesc, tokenizer: PreTrainedTokenizer, device) -> CalibDataSetType:
    if data_desc.dataset_name == "wikitext":
        traindataset, _ = get_wikitext2(tokenizer, data_desc.nsamples, data_desc.seed, data_desc.seqlen, device)
    elif data_desc.dataset_name == "pileval":
        traindataset = get_pileval(tokenizer, data_desc.nsamples, data_desc.seed, data_desc.seqlen, device)

    return traindataset


def get_calib_dataloader(data: str = "pileval",
                         tokenizer: AutoTokenizer = None,
                         batch_size: int = 1,
                         calib_size: int = 128,
                         seqlen: int = 2048,
                         device: str = 'cpu'):
    if data == "pileval":
        data = CalibDataDesc(nsamples=calib_size, seqlen=seqlen, seed=42, dataset_name="pileval")
    elif data == "wikitext":
        data = CalibDataDesc(nsamples=calib_size, seqlen=seqlen, dataset_name="wikitext")
    else:
        raise NotImplementedError

    samples = get_calib_samples(data, tokenizer, device)
    calib_dataloader = DataLoader(samples, batch_size=None, shuffle=False)

    return calib_dataloader
