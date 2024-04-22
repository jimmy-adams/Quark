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

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Union, List, Dict
import torch
from torch.utils.data import DataLoader
if TYPE_CHECKING:
    from quark.torch.algorithm.models.base import BaseQuantModelForCausalLM
from transformers import PreTrainedModel


class BaseAlgoProcessor(ABC):

    @abstractmethod
    def __init__(
        self, q_model: BaseQuantModelForCausalLM, model: PreTrainedModel, quant_algo_config: Any,
        calib_data: Union[DataLoader[torch.Tensor], DataLoader[List[Dict[str, torch.Tensor]]],
                          DataLoader[Dict[str, torch.Tensor]]]
    ) -> None:
        pass

    @abstractmethod
    def apply(self) -> None:
        pass
