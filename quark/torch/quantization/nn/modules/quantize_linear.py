#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import torch
from torch import nn
from torch.nn import functional as F
from .mixin import QuantMixin
from quark.torch.quantization.config.config import QuantizationConfig

__all__ = ["QuantLinear"]


class QuantLinear(nn.Linear, QuantMixin):
    """Quantized version of nn.Linear

    """

    def __init__(self, in_features: int, out_features: int, bias: bool, quant_config: QuantizationConfig) -> None:
        super(QuantLinear, self).__init__(in_features, out_features, bias)
        input_qspec = quant_config.input_tensors
        output_qspec = quant_config.output_tensors
        weight_qspec = quant_config.weight
        self.init_quantizer(input_qspec, output_qspec, weight_qspec)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        quant_input = self._input_quantizer(input) if self._input_quantizer else input
        quant_weight = self._weight_quantizer(self.weight) if self._weight_quantizer else self.weight

        output = F.linear(quant_input, quant_weight, bias=self.bias)
        quant_output: torch.Tensor = self._output_quantizer(output) if self._output_quantizer else output

        return quant_output

    @classmethod
    def from_float(cls, float_module: nn.Linear, layer_quant_config: QuantizationConfig) -> nn.Linear:
        bias = False if float_module.bias is None else False
        quant_linear = cls(float_module.in_features, float_module.out_features, bias, layer_quant_config)
        quant_linear.weight = float_module.weight
        quant_linear.bias = float_module.bias
        return quant_linear
