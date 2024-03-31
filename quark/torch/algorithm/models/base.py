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

from typing import Any, Tuple, Union
from typing import Dict, Optional, Type

import torch
import torch.nn as nn
from quark.torch.algorithm.awq import AwqProcessor
from quark.torch.algorithm.awq.smooth import SmoothQuantProcessor
from quark.torch.quantization.config.config import AlgoConfig
from quark.torch.algorithm.gptq import GptqProcessor
from quark.torch.algorithm.utils.calib_data import (CalibDataDesc,
                                                    default_awq_calib_data,
                                                    default_gptq_calib_data,
                                                    default_smooth_calib_data)
from quark.torch.algorithm.processor import BaseAlgoProcessor

from transformers import PretrainedConfig, PreTrainedTokenizer
from transformers import PreTrainedModel
from transformers.generation.utils import GenerateOutput
from transformers.modeling_outputs import CausalLMOutputWithPast


class BaseQuantModelForCausalLM(nn.Module):

    def __init__(self, model: PreTrainedModel, model_type: str,
                 is_quantized: bool, config: PretrainedConfig,
                 algo_config: AlgoConfig) -> None:
        super().__init__()
        self.model = model
        self.model_type = model_type
        self.is_quantized = is_quantized
        self.config = config
        self.algo_config = algo_config

    # def to(self, device: Union[str, torch.device]) -> nn.Module:
    #     return cast(nn.Module, self.model.to(device))

    def forward(self, *args: Any,
                **kwargs: Any) -> Union[Tuple[Any], CausalLMOutputWithPast]:
        return self.model(*args, **kwargs)

    def generate(self, *args: Any,
                 **kwargs: Any) -> Union[GenerateOutput, torch.LongTensor]:
        with torch.inference_mode():
            return self.model.generate(*args, **kwargs)

    @torch.no_grad()
    def quantize(self,
                 tokenizer: PreTrainedTokenizer,
                 data_loader,
                 calib_data: Optional[CalibDataDesc] = None) -> None:

        quantizer_cls_map: Dict[str, Type[BaseAlgoProcessor]] = {
            "awq": AwqProcessor,
            "gptq": GptqProcessor,
            "smoothquant": SmoothQuantProcessor
        }

        if calib_data is None:
            if self.algo_config.name == "gptq":
                calib_data = default_gptq_calib_data
            elif self.algo_config.name == "awq":
                calib_data = default_awq_calib_data
            elif self.algo_config.name == "smoothquant":
                calib_data = default_smooth_calib_data
        assert calib_data
        if (quantizer_cls := quantizer_cls_map.get(self.algo_config.name,
                                                   None)) is None:
            raise NotImplementedError(
                f"{self.algo_config.name} is not supported.")

        quantizer = quantizer_cls(self, self.model, tokenizer,
                                  self.algo_config, calib_data, data_loader)
        quantizer.apply()
        self.is_quantized = True
