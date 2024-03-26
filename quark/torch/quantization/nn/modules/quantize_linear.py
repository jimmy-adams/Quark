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

from torch import nn
from torch.nn import functional as F
from .mixin import QuantMixin
from quark.torch.quantization.config.config import QuantizationConfig

__all__ = ["QuantLinear"]


class QuantLinear(nn.Linear, QuantMixin):
    """Quantized version of nn.Linear

    """

    def __init__(self, in_features, out_features, bias,
                 quant_config: QuantizationConfig):
        super(QuantLinear, self).__init__(in_features, out_features, bias)
        input_qspec = quant_config.input_tensors
        output_qspec = quant_config.output_tensors
        weight_qspec = quant_config.weight
        self.init_quantizer(input_qspec, output_qspec, weight_qspec)

    def forward(self, input):
        quant_input = self._input_quantizer(
            input) if self._input_quantizer else input
        quant_weight = self._weight_quantizer(
            self.weight) if self._weight_quantizer else self.weight

        output = F.linear(quant_input, quant_weight, bias=self.bias)
        quant_output = self._output_quantizer(
            output) if self._output_quantizer else output

        return quant_output

    @classmethod
    def from_float(cls, float_module: nn.Linear,
                   layer_quant_config: QuantizationConfig):
        bias = False if float_module.bias is None else False
        quant_linear = cls(float_module.in_features, float_module.out_features,
                           bias, layer_quant_config)
        quant_linear.weight = float_module.weight
        quant_linear.bias = float_module.bias
        return quant_linear
