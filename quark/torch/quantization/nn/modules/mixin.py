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
from quark.torch.quantization.tensor_quantize import FakeQuantize
from quark.torch.quantization.config.config import QuantizationSpec


class QuantMixin:

    def init_quantizer(self, input_qspec: Optional[QuantizationSpec], output_qspec: Optional[QuantizationSpec],
                       weight_qspec: Optional[QuantizationSpec]) -> None:
        self._input_quantizer = FakeQuantize(input_qspec) if input_qspec else None
        self._output_quantizer = FakeQuantize(output_qspec) if output_qspec else None
        self._weight_quantizer = FakeQuantize(weight_qspec) if weight_qspec else None

    @property
    def input_quantizer(self) -> Optional[FakeQuantize]:
        return self._input_quantizer

    @property
    def weight_quantizer(self) -> Optional[FakeQuantize]:
        return self._weight_quantizer

    @property
    def output_quantizer(self) -> Optional[FakeQuantize]:
        return self._output_quantizer
