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

from typing import Optional
import gc
import torch
from quark.torch.quantization.config.type import Dtype


def clear_memory(weight: Optional[torch.Tensor] = None) -> None:
    if weight is not None:
        del weight
    gc.collect()
    torch.cuda.empty_cache()


def validate_qmin_qmax(quant_min: int, quant_max: int) -> None:
    assert (quant_min < quant_max), "qmin must be less than qmax."


def calculate_qmin_qmax(dtype: Dtype) -> tuple[Optional[int], Optional[int]]:
    # Fallback onto default 8-bit qmin and qmax calculation if dynamic range is not used.
    if dtype == Dtype.int8:
        quant_min, quant_max = -128, 127
    elif dtype == Dtype.int4:
        quant_min, quant_max = -8, 7
    elif dtype == Dtype.uint4:
        quant_min, quant_max = 0, 15
    else:
        quant_min, quant_max = None, None
    return quant_min, quant_max
