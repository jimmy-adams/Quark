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

import torch


def compute_mean_sqnr(preds: torch.Tensor,
                      target: torch.Tensor) -> torch.Tensor:
    """
    compute signal to quantization noise ratio
    """
    assert preds.shape == target.shape

    if preds.ndim == 1:
        preds = preds.unsqueeze(0)
        target = target.unsqueeze(0)

    preds = preds.view(preds.size(0), -1)
    target = target.view(target.size(0), -1)

    eps = torch.finfo(preds.dtype).eps

    quant_noise = target - preds

    quant_noise_power_sum = torch.sum(torch.pow(quant_noise, 2), dim=-1) + eps

    target_power_sum = torch.sum(torch.pow(target, 2), dim=-1) + eps
    mean_sqnr_error = torch.mean(target_power_sum / quant_noise_power_sum)
    return 10 * torch.log10(mean_sqnr_error)


def compute_mean_cosine_similarity(preds: torch.Tensor,
                                   target: torch.Tensor) -> torch.Tensor:
    """
    compute cosine similarity
    """
    assert preds.shape == target.shape

    if preds.ndim == 1:
        preds = preds.unsqueeze(0)
        target = target.unsqueeze(0)

    preds = preds.view(preds.size(0), -1)
    target = target.view(target.size(0), -1)

    output = torch.nn.functional.cosine_similarity(preds, target, dim=1)
    mean_cosine_similarity = torch.mean(output)
    return mean_cosine_similarity


def compute_mean_mse(preds: torch.Tensor,
                     target: torch.Tensor) -> torch.Tensor:
    """
    compute mse error
    """
    assert preds.shape == target.shape
    loss = torch.nn.functional.mse_loss(target, preds)
    max_val = torch.max(torch.abs(target))
    return loss / max_val


def compute_error(preds: torch.Tensor, target: torch.Tensor,
                  metric: str) -> float:
    metric_fn = {
        "norm_mse": compute_mean_mse,
        "sqnr": compute_mean_sqnr,
        "cosine_similarity": compute_mean_cosine_similarity
    }.get(metric)

    assert metric_fn
    return metric_fn(preds, target).item()


def compute_l1_loss(preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    compute l1 loss
    """
    assert preds.shape == target.shape
    loss = torch.nn.functional.l1_loss(target, preds)
    return loss


def compute_smooth_l1_loss(preds: torch.Tensor,
                           target: torch.Tensor) -> torch.Tensor:
    """
    compute smooth l1 loss
    """
    assert preds.shape == target.shape
    loss = torch.nn.functional.smooth_l1_loss(target, preds)
    return loss


def compute_l2_loss(preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    compute mse error
    """
    assert preds.shape == target.shape
    loss = torch.nn.functional.mse_loss(target, preds)
    return loss
