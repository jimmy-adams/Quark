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
"""Quark Quantization API for PyTorch."""

import fnmatch
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Dict, Optional, Union, List
from dataclasses import fields
from quark.torch.quantization.config.config import Config, QuantizationConfig
from quark.torch.quantization.config.config_verification import init_quantization_config, verify_quantization_spec
from quark.torch.quantization.transformation.model_transformation import set_op_by_name
from quark.torch.quantization.nn.modules.quantize_linear import QuantLinear
from quark.torch.quantization.tensor_quantize import FakeQuantize
from quark.torch.utils.log import DebugLogger, ScreenLogger

__all__ = ["AMDTorchQuantizer"]

in_place_replace_ops = DebugLogger(name="in_place_replace_ops")
logger = ScreenLogger(__name__)


class AMDTorchQuantizer:
    """
    Provides an API for quantizing deep learning models using PyTorch. This class handles the
    configuration and processing of the model for quantization based on user-defined parameters.

    Args:
        config (Config): Configuration object containing settings for quantization.

    Note:
        It is essential to ensure that the 'config' provided has all necessary quantization parameters defined.
        This class assumes that the model is compatible with the quantization settings specified in 'config'.
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self.is_all_dynamic: Optional[bool] = None
        self.is_weight_only: Optional[bool] = None
        self.model: Optional[nn.Module] = None
        self.init_config()
        self.device = None

    def quantize_model(
        self, model: nn.Module, dataloader: Union[DataLoader[torch.Tensor], DataLoader[List[Dict[str, torch.Tensor]]],
                                                  DataLoader[Dict[str, torch.Tensor]]]
    ) -> nn.Module:
        """
        This function aims to quantize the given PyTorch model to optimize its performance and reduce its size. This function accepts a model and a torch dataloader.
        The dataloader is used to provide data necessary for calibration during the quantization process.
        Depending on the type of data provided (either tensors directly or structured as lists or dictionaries of tensors), the function will adapt
        the quantization approach accordingly.

        Parameters:
            model (nn.Module): The PyTorch model to be quantized. This model should be already trained and ready for quantization.
            dataloader (Union[DataLoader[torch.Tensor], DataLoader[List[Dict[str, torch.Tensor]]], DataLoader[Dict[str, torch.Tensor]]]):
                The DataLoader providing data that the quantization process will use for calibration. This can be a simple DataLoader returning
                tensors, or a more complex structure returning either a list of dictionaries or a dictionary of tensors.

        Returns:
            nn.Module: The quantized version of the input model. This model is now optimized for inference with reduced size and potentially improved
            performance on targeted devices.

        **Examples**:

            .. code-block:: python

                quantized_model = self.quantize_model(model, dataloader)

        Note:
            It's important that the model and dataloader are compatible in terms of the data they expect and produce. Misalignment in data handling
            between the model and the dataloader can lead to errors during the quantization process.
        """

        self.model = model

        # step1[optional]: pre quant optimization

        # step2: prepare quantizable model, in-place replace linear or other types which need quantization
        # setup  quant config per layer
        logger.info("In-place OPs replacement start.")
        named_modules = dict(self.model.named_modules(remove_duplicate=False))
        module_configs: Dict[str, QuantizationConfig] = {}
        for name, module in named_modules.items():
            if isinstance(module, torch.nn.Linear):
                excluded = False
                for name_pattern in self.config.exclude:
                    if fnmatch.fnmatch(name, name_pattern):
                        excluded = True
                        break
                if excluded:
                    continue

                reset = False
                for name_pattern, quant_config in self.config.layer_quant_config.items():
                    if fnmatch.fnmatch(name, name_pattern):
                        module_configs[name] = quant_config
                        reset = True
                        break

                if not reset:
                    module_configs[name] = self.config.global_quant_config
        # Inplace replace
        for name, module in tqdm(named_modules.items()):
            if name in module_configs:
                qlinear_module = QuantLinear.from_float(module, module_configs[name])
                set_op_by_name(self.model, name, qlinear_module)
                in_place_replace_ops.debug(name)
        logger.info("In-place OPs replacement end.")

        # step3[optional]: apply advanced quant algo such as gptq/awq ...
        for module in self.model.modules():
            if isinstance(module, FakeQuantize):
                module.disable_fake_quant()
                module.disable_observer()

        if self.config.algo_config is not None:
            self.apply_advanced_quant_algo(dataloader)

        # step4[optional]: do calibration
        # just calib, turn off quantize
        if self.is_all_dynamic is True:
            logger.info("Dynamic quantization, no calibration.")
        elif self.is_weight_only is True:
            logger.info("Weight only quantization start.")
            for module in self.model.modules():
                if isinstance(module, FakeQuantize):
                    module.enable_observer()
                    module.disable_fake_quant()

            # TODO: Change SmoothQuant to Pre-Process
            if (self.config.algo_config is None) or self.config.algo_config.name in ['smoothquant']:
                for data in dataloader:
                    if isinstance(data, dict):
                        self.model(**data)
                    else:
                        self.model(data)
                    break
            logger.info("Weight only quantization end.")
        else:
            logger.info("Calibration start.")
            for module in self.model.modules():
                if isinstance(module, FakeQuantize):
                    module.enable_observer()
                    module.disable_fake_quant()

            for data in tqdm(dataloader):
                if isinstance(data, dict):
                    self.model(**data)
                else:
                    self.model(data)
            logger.info("Calibration end.")

        # step5[optional]: do evaluation, turn on quantize
        # TODO: Add fake_quant to GPTQ
        if (self.config.algo_config) and self.config.algo_config.name in ['gptq']:
            for module in self.model.modules():
                if isinstance(module, FakeQuantize):
                    module.disable_observer()
                    module.disable_fake_quant()
        else:
            for module in self.model.modules():
                if isinstance(module, FakeQuantize):
                    module.disable_observer()
                    module.enable_fake_quant()
        return self.model

    def init_config(self) -> None:
        logger.info("Configuration checking start.")
        config = self.config
        verify_quantization_spec(config)
        # TODO: Verify quant algo

        self.is_all_dynamic = True
        self.is_weight_only = True
        for field in fields(Config):
            if field.name in ["global_quant_config"]:
                quantization_config = getattr(config, field.name)
                is_dynamic, is_weight_only = init_quantization_config(quantization_config)
                if is_weight_only is False:
                    self.is_weight_only = is_weight_only
                if is_dynamic is False:
                    self.is_all_dynamic = False
            elif field.name in ["layer_type_quant_config", "layer_quant_config"]:
                quantization_config_list = getattr(config, field.name)
                for quantization_config in quantization_config_list.values():
                    is_dynamic, is_weight_only = init_quantization_config(quantization_config)
                    if is_weight_only is False:
                        self.is_weight_only = is_weight_only
                    if is_dynamic is False:
                        self.is_all_dynamic = False

        config_parsing_result = ''
        if self.is_weight_only:
            config_parsing_result = 'weight only'
        elif self.is_all_dynamic:
            config_parsing_result = 'dynamic'
        else:
            config_parsing_result = 'static'
        logger.info(
            f"Configuration checking end. The configuration is effective. This is {config_parsing_result} quantization."
        )

    def apply_advanced_quant_algo(self, dataloader: DataLoader[List[Dict[str, torch.Tensor]]]) -> None:
        logger.info("Advanced algorithm start.")
        assert self.config.algo_config is not None
        assert self.model is not None
        self.device = self.model.device

        from quark.torch.algorithm.models.base import BaseQuantModelForCausalLM

        self.wraped_model_with_algo = BaseQuantModelForCausalLM(model=self.model,
                                                                is_quantized=False,
                                                                config=self.model.config,
                                                                algo_config=self.config.algo_config)

        self.wraped_model_with_algo.quantize(dataloader)

        self.model = self.wraped_model_with_algo.model.cpu()
        assert self.model is not None
        self.model = self.model.to(self.device)
        logger.info("Advanced algorithm end.")
