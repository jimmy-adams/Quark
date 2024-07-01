#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from typing import Any, Optional
import torch
from torch import nn
from torch.nn import functional as F
from .mixin import QuantMixin
from quark.torch.quantization.config.config import QuantizationConfig

__all__ = ["QuantLinear"]


class QuantLinear(nn.Linear, QuantMixin):
    """Quantized version of nn.Linear

    """

    def __init__(self, in_features: int, out_features: int, bias: bool, quant_config: QuantizationConfig,
                 **kwargs: Any) -> None:
        super(QuantLinear, self).__init__(in_features, out_features, bias)
        if not bias:
            # if bias is None Modify user settings
            quant_config.bias = None
        input_qspec = quant_config.input_tensors
        output_qspec = quant_config.output_tensors
        weight_qspec = quant_config.weight
        bias_qspec = quant_config.bias
        self.init_quantizer(input_qspec, output_qspec, weight_qspec, bias_qspec, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        quant_input = self.get_quant_input(args[0])
        quant_weight = self.get_quant_weight(self.weight)
        quant_bias = self.get_quant_bias(self.bias)
        output = F.linear(quant_input, quant_weight, bias=quant_bias)
        quant_output: torch.Tensor = self.get_quant_output(output)

        return quant_output

    @classmethod
    def from_float(cls,
                   float_module: nn.Module,
                   layer_quant_config: QuantizationConfig,
                   reload: bool = False,
                   weight_tensor: Optional[torch.Tensor] = None,
                   bias_tensor: Optional[torch.Tensor] = None) -> nn.Linear:
        bias = False if (float_module.bias is None) and (reload is False or bias_tensor is None) else True
        quant_linear = cls(float_module.in_features, float_module.out_features, bias, layer_quant_config, reload=reload)
        if reload is True and weight_tensor is not None:
            quant_linear.weight.data = weight_tensor.to(float_module.weight.device)
        else:
            quant_linear.weight = float_module.weight

        if reload is True and bias_tensor is not None:
            quant_linear.bias.data = bias_tensor.to(float_module.weight.device)
        else:
            quant_linear.bias = float_module.bias
        return quant_linear
