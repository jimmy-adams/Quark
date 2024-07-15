#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Quark Algorithm/Pre-Quant Optimization API for PyTorch."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, List, Optional, Union
from quark.torch.utils.log import ScreenLogger
from quark.torch.quantization.config.config import Config
from quark.torch.quantization.tensor_quantize import FakeQuantize

logger = ScreenLogger(__name__)

__all__ = ["apply_pre_quantization_optimization", "apply_advanced_quant_algo"]


@torch.no_grad()
def apply_pre_quantization_optimization(
    model: nn.Module,
    config: Config,
    dataloader: Optional[Union[DataLoader[torch.Tensor], DataLoader[List[Dict[str, torch.Tensor]]],
                               DataLoader[Dict[str, torch.Tensor]]]] = None
) -> nn.Module:
    if config.pre_quant_opt_config is not None:
        logger.info("Pre-quantization optimization start.")

        if not isinstance(config.pre_quant_opt_config, List):
            pre_quant_opts = [config.pre_quant_opt_config]

        for pre_quant_opt_config in pre_quant_opts:
            assert hasattr(config.pre_quant_opt_config, "processor")

            pre_quant_optimizer = config.pre_quant_opt_config.processor(model, pre_quant_opt_config, dataloader)
            pre_quant_optimizer.apply()

        logger.info("Pre-quantization optimization end.")
    return model


@torch.no_grad()
def apply_advanced_quant_algo(
    model: nn.Module,
    config: Config,
    dataloader: Optional[Union[DataLoader[torch.Tensor], DataLoader[List[Dict[str, torch.Tensor]]],
                               DataLoader[Dict[str, torch.Tensor]]]] = None
) -> nn.Module:
    if config.algo_config is not None:
        logger.info("Advanced algorithm start.")
        assert hasattr(config.algo_config, "processor")
        device = model.device

        for module in model.modules():
            if isinstance(module, FakeQuantize):
                module.disable_fake_quant()
                module.disable_observer()

        quantizer = config.algo_config.processor(model, config.algo_config, dataloader)
        quantizer.apply()

        model = model.cpu()
        model = model.to(device)
        logger.info("Advanced algorithm end.")
    return model
