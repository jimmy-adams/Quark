#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import torch
from typing import Optional, Any, Dict
from quark.torch.quantization.tensor_quantize import FakeQuantize
from quark.torch.quantization.config.config import QuantizationSpec


class QuantMixin(torch.nn.Module):

    def init_quantizer(self, input_qspec: Optional[QuantizationSpec], output_qspec: Optional[QuantizationSpec],
                       weight_qspec: Optional[QuantizationSpec], bias_qspec: Optional[QuantizationSpec],
                       **kwargs: Any) -> None:
        self._input_quantizer = FakeQuantize(input_qspec, **kwargs) if input_qspec else None
        self._output_quantizer = FakeQuantize(output_qspec, **kwargs) if output_qspec else None
        self._weight_quantizer = FakeQuantize(weight_qspec, **kwargs) if weight_qspec else None
        self._bias_quantizer = FakeQuantize(bias_qspec, **kwargs) if bias_qspec else None

    @property
    def input_quantizer(self) -> Optional[FakeQuantize]:
        return self._input_quantizer

    @property
    def weight_quantizer(self) -> Optional[FakeQuantize]:
        return self._weight_quantizer

    @property
    def output_quantizer(self) -> Optional[FakeQuantize]:
        return self._output_quantizer

    def get_quant_input(self, x: torch.Tensor) -> Any:
        return self._input_quantizer(x) if self._input_quantizer else x

    def get_quant_output(self, x: torch.Tensor) -> Any:
        return self._output_quantizer(x) if self._output_quantizer else x

    def get_quant_weight(self, x: torch.Tensor) -> Any:
        return self._weight_quantizer(x) if self._weight_quantizer else x

    def get_quant_bias(self, x: Any) -> Any:
        return self._bias_quantizer(x) if self._bias_quantizer and x is not None else x

    def load_quant_params(self, params_dict: Dict[str, torch.Tensor]) -> None:
        device = next(self.parameters()).device
        if hasattr(self, "_input_quantizer") and self._input_quantizer is not None:
            if params_dict.get("input_scale", None) is not None:
                self._input_quantizer.scale.data = params_dict["input_scale"].to(device)
            if params_dict.get("input_zero_point", None) is not None:
                self._input_quantizer.zero_point.data = params_dict["input_zero_point"].to(device)

        if hasattr(self, "_output_quantizer") and self._output_quantizer is not None:
            if params_dict.get("output_scale", None) is not None:
                self._output_quantizer.scale.data = params_dict["output_scale"].to(device)
            if params_dict.get("output_zero_point", None) is not None:
                self._output_quantizer.zero_point.data = params_dict["output_zero_point"].to(device)

        if hasattr(self, "_weight_quantizer") and self._weight_quantizer is not None:
            if params_dict.get("weight_scale", None) is not None:
                self._weight_quantizer.scale.data = params_dict["weight_scale"].to(device)
            if params_dict.get("weight_zero_point", None) is not None:
                self._weight_quantizer.zero_point.data = params_dict["weight_zero_point"].to(device)

        if hasattr(self, "_bias_quantizer") and self._bias_quantizer is not None:
            if params_dict.get("bias_scale", None) is not None:
                self._bias_quantizer.scale.data = params_dict["bias_scale"].to(device)
            if params_dict.get("bias_zero_point", None) is not None:
                self._bias_quantizer.zero_point.data = params_dict["bias_zero_point"].to(device)
