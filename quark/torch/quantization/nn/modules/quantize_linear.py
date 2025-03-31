#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from typing import Any, Optional, Dict, List, OrderedDict
import torch
from torch import nn
from torch.nn import functional as F
from .mixin import QuantMixin
from quark.torch.export.constants import FAKE_QUANTIZED_LOAD_MAP, SAVE_MAP
from quark.torch.quantization.config.config import QuantizationConfig
from quark.shares.utils.log import ScreenLogger
from quark.torch.quantization.constants import INT_QUANT_DTYPES
from quark.shares.utils.import_utils import is_accelerate_available
if is_accelerate_available():
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module

logger = ScreenLogger(__name__)

__all__ = ["QuantLinear"]


class QuantLinear(nn.Linear, QuantMixin):
    """Quantized version of nn.Linear

    """

    def __init__(self, in_features: int, out_features: int, device: torch.device, bias: bool,
                 quant_config: QuantizationConfig, **kwargs: Any) -> None:
        super(QuantLinear, self).__init__(in_features, out_features, bias)
        if not bias:
            # if bias is None Modify user settings
            quant_config.bias = None
        self.init_quantizer(quant_config, device, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        quant_input = self.get_quant_input(args[0])
        quant_weight = self.get_quant_weight(self.weight)
        quant_bias = self.get_quant_bias(self.bias)
        output = F.linear(quant_input, quant_weight, bias=quant_bias)
        quant_output: torch.Tensor = self.get_quant_output(output)

        return quant_output

    # In the original __init__ function of torch.nn.Linear,
    # the reset_parameters function is called, which takes up a lot of time.
    # This is the reason why inplace ops replacement is slow.
    # Therefore, overload this function in this class to skip the parameter
    # allocation operation, reducing the time of inplace ops replacement.
    def reset_parameters(self) -> None:
        pass

    @classmethod
    def from_float(cls,
                   float_module: nn.Module,
                   layer_quant_config: QuantizationConfig,
                   reload: bool = False,
                   weight_tensor: Optional[torch.Tensor] = None,
                   bias_tensor: Optional[torch.Tensor] = None,
                   device: Optional[torch.device] = None) -> nn.Linear:
        if device is None:
            device = float_module.weight.device

        # for multi_device
        buffer_device = device
        quark_hook = None
        if hasattr(float_module, "_hf_hook"):
            # if quant_linear.weight.data = weight_tensor.to(float_module.weight.device)
            # Originally there was a value, but when it was created because it was created based on the device of the original module,
            # then all these buffers of the offloaded module would be kicked to the meta and then these values are lost.

            # Note: on the other hand， due to the difference between cuda and cpu hardware architecture and calculation precision,
            # it will lead to the difference in the last few bits of the value obtained from the calculation.
            # So get the buffer to the right device in the first place.
            hook = float_module._hf_hook
            # Default of hook.offload_buffers is False, we can't actually offload scale and zero, which would cause their values to be lost, unless you write them in weight_map.
            quark_hook = AlignDevicesHook(execution_device=hook.execution_device,
                                          offload=hook.offload,
                                          io_same_device=hook.io_same_device,
                                          weights_map=hook.weights_map,
                                          offload_buffers=hook.offload_buffers,
                                          place_submodules=hook.place_submodules,
                                          skip_keys=hook.skip_keys,
                                          tied_params_map=hook.tied_params_map)
            if buffer_device == torch.device("meta"):
                buffer_device = float_module._hf_hook.execution_device

        bias = False if (float_module.bias is None) and (reload is False or bias_tensor is None) else True
        quant_linear = cls(float_module.in_features,
                           float_module.out_features,
                           buffer_device,
                           bias,
                           layer_quant_config,
                           reload=reload)
        if reload is True and weight_tensor is not None:
            quant_linear.weight.data = weight_tensor.to(device)
        else:
            quant_linear.weight = float_module.weight

        if reload is True and bias_tensor is not None:
            quant_linear.bias.data = bias_tensor.to(device)
        else:
            quant_linear.bias = float_module.bias
        # for multi_device
        if quark_hook is not None:
            add_hook_to_module(quant_linear, quark_hook)
        return quant_linear

    def state_dict(self, *args: Any, destination: Any = None, prefix: str = "", keep_vars: bool = False) -> Any:
        # Save scale, zeropoint of realquantizer directly at the qparamlinear level.
        # Since the recursive call of `state_dict`, Overloading `_save_to_state_dict` can not prevent real_quantizer from calling its `_save_to_state_dict`.

        # TODO: do we really need this controlflow? why?
        if not hasattr(self, 'export_enabled') or not self.export_enabled.item() == 1:
            return super().state_dict(*args, destination=destination, prefix=prefix, keep_vars=keep_vars)

        # TODO: Why don't we just call super().state_dict and simply rename keys,
        # as this is the only thing that we should need to do here?
        name_map = SAVE_MAP
        if destination is None:  # pragma: no cover
            destination = OrderedDict()
            destination._metadata = OrderedDict()

        if self.weight is not None:
            destination[prefix + name_map["weight"]] = self.weight if keep_vars else self.weight.detach()
        if self.bias is not None:
            destination[prefix + "bias"] = self.bias if keep_vars else self.bias.detach()

        # scales and zero_points
        if self.weight_quantizer is not None and self.weight_quantizer.quant_spec.is_dynamic is False:
            if hasattr(self.weight_quantizer, "scale") and self.weight_quantizer.scale is not None:
                destination[prefix + name_map[
                    "weight_scale"]] = self.weight_quantizer.scale if keep_vars else self.weight_quantizer.scale.detach(
                    )
            if hasattr(self.weight_quantizer,
                       "zero_point") and self.weight_quantizer.zero_point is not None and getattr(
                           self.weight_qspec, "dtype", None) in INT_QUANT_DTYPES:

                destination[prefix + name_map[
                    "weight_zero_point"]] = self.weight_quantizer.zero_point if keep_vars else self.weight_quantizer.zero_point.detach(
                    )

        # TODO: Does bias get special treatment in awq cases?
        if self.bias_quantizer is not None and self.bias_quantizer.quant_spec.is_dynamic is False:
            if self.bias_quantizer.scale is not None:
                destination[
                    prefix +
                    "bias_scale"] = self.bias_quantizer.scale if keep_vars else self.bias_quantizer.scale.detach()
            if self.bias_quantizer.zero_point is not None and getattr(self.bias_qspec, "dtype",
                                                                      None) in INT_QUANT_DTYPES:
                destination[
                    prefix +
                    "bias_zero_point"] = self.bias_quantizer.zero_point if keep_vars else self.bias_quantizer.zero_point.detach(
                    )
        if self.input_quantizer is not None and self.input_quantizer.quant_spec.is_dynamic is False:
            if self.input_quantizer.scale is not None:
                destination[
                    prefix +
                    "input_scale"] = self.input_quantizer.scale if keep_vars else self.input_quantizer.scale.detach()

            if self.input_quantizer.zero_point is not None and getattr(self.input_qspec, "dtype",
                                                                       None) in INT_QUANT_DTYPES:

                destination[
                    prefix +
                    "input_zero_point"] = self.input_quantizer.zero_point if keep_vars else self.input_quantizer.zero_point.detach(
                    )
        if self.output_quantizer is not None and self.output_quantizer.quant_spec.is_dynamic is False:
            if self.output_quantizer.scale is not None:
                destination[
                    prefix +
                    "output_scale"] = self.output_quantizer.scale if keep_vars else self.output_quantizer.scale.detach(
                    )
            if self.output_quantizer.zero_point is not None and getattr(self.output_qspec, "dtype",
                                                                        None) in INT_QUANT_DTYPES:
                destination[
                    prefix +
                    "output_zero_point"] = self.output_quantizer.zero_point if keep_vars else self.output_quantizer.zero_point.detach(
                    )
        if hasattr(self, "weight_scale1") and self.weight_scale1 is not None:
            destination[prefix + "weight_scale1"] = self.weight_scale1 if keep_vars else self.weight_scale1.detach()
        return destination

    def _load_from_state_dict(
        self,
        state_dict: Dict[str, Any],
        prefix: str,
        local_metadata: Dict[str, Any],
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        rename_map = FAKE_QUANTIZED_LOAD_MAP
        keys = list(state_dict.keys())

        # Handle parameter renaming
        for name in keys:
            full_name = name
            to_remap = name[len(prefix):]
            if rename_map is not None and to_remap in rename_map:
                suffix = rename_map[to_remap]
                full_name = prefix + suffix
            param = state_dict[name]
            # Backward compatibility: loading 1-dim tensor from 0.3.* to version 0.4+
            if ("scale" in name or "zero_point" in name) and param.ndim == 0 and param.ndim == 1:
                param = param[0]
            if full_name != name:
                state_dict[full_name] = param
                del state_dict[name]

        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                                      error_msgs)  # type: ignore
