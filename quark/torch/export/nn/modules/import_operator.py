#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations
import quark.torch.kernel  # noqa
from typing import Optional
import torch
from torch import nn
from quark.torch.utils.pack import create_pack_method
from quark.torch.quantization.config.type import Dtype
from quark.torch.quantization.config.config import QuantizationSpec, QuantizationConfig
from quark.torch.export.nn.modules.export_operator import INT_QUANT_DTYPES
from quark.torch.quantization.config.type import QSchemeType
from quark.torch.quantization.utils import calculate_qmin_qmax


class ImportOperator(nn.Module):

    def init_quant_info(self,
                        weight_qconfig: Optional[QuantizationSpec] = None,
                        weight_scale: Optional[torch.Tensor] = None,
                        weight_zero_point: Optional[torch.Tensor] = None,
                        bias_qconfig: Optional[QuantizationSpec] = None,
                        bias_scale: Optional[torch.Tensor] = None,
                        bias_zero_point: Optional[torch.Tensor] = None,
                        input_qconfig: Optional[QuantizationSpec] = None,
                        input_scale: Optional[torch.Tensor] = None,
                        input_zero_point: Optional[torch.Tensor] = None,
                        output_qconfig: Optional[QuantizationSpec] = None,
                        output_scale: Optional[torch.Tensor] = None,
                        output_zero_point: Optional[torch.Tensor] = None,
                        reorder: bool = True,
                        custom_mode: str = "quark",
                        legacy: bool = False) -> None:
        self.weight_qconfig = weight_qconfig
        self.weight_scale = weight_scale
        self.weight_zero_point = weight_zero_point
        self.bias_qconfig = bias_qconfig
        self.bias_scale = bias_scale
        self.bias_zero_point = bias_zero_point
        self.input_qconfig = input_qconfig
        self.input_scale = input_scale
        self.input_zero_point = input_zero_point
        self.output_qconfig = output_qconfig
        self.output_scale = output_scale
        self.output_zero_point = output_zero_point
        self.reorder = reorder
        self.custom_mode = custom_mode

        self.input_quant_min = None
        self.input_quant_max = None
        self.output_quant_min = None
        self.output_quant_max = None

        # quark<1.0 used to not transpose weight scales for int4/uint4 per-group quantization, but transpose them for AWQ (int4, uint4, int8, uint8).
        # For some reason, quark>=1.0 ALWAYS transposes weight scales for int4/uint4 per-group quantization, but never for int8/uint8 quantization.
        # This is very confusing.
        self.transpose_weight_scale = None
        if self.weight_qconfig is not None:
            if (legacy and custom_mode == "awq") or (self.weight_qconfig.qscheme == QSchemeType.per_group
                                                     and self.weight_qconfig.dtype in [Dtype.int4, Dtype.uint4]):
                self.transpose_weight_scale = True
            else:
                self.transpose_weight_scale = False

        if self.input_qconfig is not None and self.input_qconfig.qscheme == QSchemeType.per_group and self.input_qconfig.dtype in [
                Dtype.int4, Dtype.uint4
        ]:  # pragma: no cover
            self.transpose_input_scale = True
        else:
            self.transpose_input_scale = False

        if self.output_qconfig is not None and self.output_qconfig.qscheme == QSchemeType.per_group and self.output_qconfig.dtype in [
                Dtype.int4, Dtype.uint4
        ]:  # pragma: no cover
            self.transpose_output_scale = True
        else:
            self.transpose_output_scale = False

        if self.input_qconfig is not None:
            if self.input_qconfig.dtype is Dtype.mx:  # pragma: no cover
                assert self.input_qconfig.mx_element_dtype is not None
                self.input_quant_min, self.input_quant_max = calculate_qmin_qmax(self.input_qconfig.mx_element_dtype)
            elif self.input_qconfig.dtype in [Dtype.mx6, Dtype.mx9]:  # pragma: no cover
                self.input_quant_min = self.input_quant_max = 0.0
            else:
                self.input_quant_min, self.input_quant_max = calculate_qmin_qmax(self.input_qconfig.dtype)

        if self.output_qconfig is not None:
            if self.output_qconfig.dtype is Dtype.mx:  # pragma: no cover
                assert self.output_qconfig.mx_element_dtype is not None
                self.output_quant_min, self.output_quant_max = calculate_qmin_qmax(self.output_qconfig.mx_element_dtype)
            elif self.output_qconfig.dtype in [Dtype.mx6, Dtype.mx9]:  # pragma: no cover
                self.output_quant_min = self.output_quant_max = 0.0
            else:
                self.output_quant_min, self.output_quant_max = calculate_qmin_qmax(self.output_qconfig.dtype)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        dtype = input.dtype

        # Retrieved the fake-quantized high precision weight.
        if self.weight_qconfig is not None:
            pack_method = create_pack_method(
                qscheme=self.weight_qconfig.qscheme.value,  # type: ignore[union-attr]
                dtype=self.weight_qconfig.dtype.value)

            if self.custom_mode == "awq":
                weight = pack_method.unpack(self.qweight.data, self.reorder)
                weight_zero_point = pack_method.unpack(self.qzeros, self.reorder)
            else:
                weight = pack_method.unpack(self.weight.data, self.reorder)

                weight_zero_point = None
                if self.weight_zero_point is not None:
                    weight_zero_point = pack_method.unpack(self.weight_zero_point, self.reorder)

            # See the comment in the __init__ method for the context around this controlflow. There is some unnecessary complexity here.
            if self.transpose_weight_scale:
                if self.custom_mode == "awq":
                    weight_scale = self.scales.data.t().contiguous()
                else:
                    weight_scale = self.weight_scale.data.t().contiguous()  # type: ignore[union-attr]
            else:
                weight_scale = self.weight_scale

            weight = quark.torch.kernel.dequantize(  # type: ignore[attr-defined]
                self.weight_qconfig.dtype.value, weight, weight_scale, weight_zero_point, self.weight_qconfig.ch_axis,
                self.weight_qconfig.group_size, self.weight_qconfig.qscheme.value).to(dtype)  # type: ignore[union-attr]
            self.dequantized_weight = weight
        else:
            weight = self.weight

        if self.bias is not None and self.bias_qconfig is not None:
            pack_method = create_pack_method(
                qscheme=self.bias_qconfig.qscheme.value,  # type: ignore[union-attr]
                dtype=self.bias_qconfig.dtype.value)
            bias = pack_method.unpack(self.bias.data, self.reorder)

            bias_zero_point = None
            if self.bias_zero_point is not None:
                bias_zero_point = pack_method.unpack(self.bias_zero_point, self.reorder)

            bias = quark.torch.kernel.dequantize(  # type: ignore[attr-defined]
                self.bias_qconfig.dtype.value, bias, self.bias_scale, bias_zero_point, self.bias_qconfig.ch_axis,
                self.bias_qconfig.group_size, self.bias_qconfig.qscheme.value).to(dtype)  # type: ignore[union-attr]
        else:
            bias = self.bias

        if self.input_qconfig is not None:
            pack_method = create_pack_method(
                qscheme=self.input_qconfig.qscheme.value,  # type: ignore[union-attr]
                dtype=self.input_qconfig.dtype.value)

            input_zero_point = None

            if self.input_zero_point is not None:  # pragma: no cover
                input_zero_point = pack_method.unpack(self.input_zero_point, self.reorder)

            input_scale = self.input_scale
            if self.transpose_input_scale:  # pragma: no cover
                input_scale = input_scale.t().contiguous()  # type: ignore[union-attr]

            input = quark.torch.kernel.scaled_fake_quantize(  # type: ignore[attr-defined]
                self.input_qconfig.dtype.value,
                input,
                self.input_scale,
                input_zero_point,
                self.input_qconfig.ch_axis,
                self.input_qconfig.group_size,
                self.input_quant_min,
                self.input_quant_max,
                self.input_qconfig.round_method,
                self.input_qconfig.qscheme.value,  # type: ignore[union-attr]
                None).to(dtype)

        output = self.func_method(input, weight, bias)

        if self.output_qconfig is not None:
            pack_method = create_pack_method(
                qscheme=self.output_qconfig.qscheme.value,  # type: ignore[union-attr]
                dtype=self.output_qconfig.dtype.value)

            output_zero_point = None
            if self.output_zero_point is not None:  # pragma: no cover
                output_zero_point = pack_method.unpack(self.output_zero_point, self.reorder)

            output_scale = self.output_scale
            if self.transpose_output_scale:  # pragma: no cover
                output_scale = output_scale.t().contiguous()  # type: ignore[union-attr]

            output = quark.torch.kernel.scaled_fake_quantize(  # type: ignore[attr-defined]
                self.output_qconfig.dtype.value,
                output,
                self.output_scale,
                output_zero_point,
                self.output_qconfig.ch_axis,
                self.output_qconfig.group_size,
                self.output_quant_min,
                self.output_quant_max,
                self.output_qconfig.round_method,
                self.output_qconfig.qscheme.value,  # type: ignore[union-attr]
                None).to(dtype)
        return output

    def func_method(self, input: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]) -> torch.Tensor:
        raise NotImplementedError("This method should be overridden by subclasses")


class ImportLinear(ImportOperator):

    def __init__(self,
                 in_features: int,
                 out_features: int,
                 device: torch.device,
                 bias: bool,
                 quantization_config: QuantizationConfig,
                 weight_scale: Optional[torch.Tensor] = None,
                 weight_zero_point: Optional[torch.Tensor] = None,
                 bias_scale: Optional[torch.Tensor] = None,
                 bias_zero_point: Optional[torch.Tensor] = None,
                 input_scale: Optional[torch.Tensor] = None,
                 input_zero_point: Optional[torch.Tensor] = None,
                 output_scale: Optional[torch.Tensor] = None,
                 output_zero_point: Optional[torch.Tensor] = None,
                 reorder: bool = True,
                 custom_mode: str = "quark",
                 dtype: torch.dtype = torch.float32,
                 legacy: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        if bias:
            self.bias: Optional[torch.nn.Parameter] = torch.nn.Parameter(torch.empty((out_features, ),
                                                                                     device=device,
                                                                                     dtype=dtype),
                                                                         requires_grad=False)
        else:
            self.bias = None

        if quantization_config.weight is None:
            self.weight = torch.nn.Parameter(torch.empty((out_features, in_features), device=device, dtype=dtype),
                                             requires_grad=False)

        self.device = device
        self.init_quant_info(weight_qconfig=quantization_config.weight,
                             weight_scale=weight_scale,
                             weight_zero_point=weight_zero_point,
                             bias_qconfig=quantization_config.bias,
                             bias_scale=bias_scale,
                             bias_zero_point=bias_zero_point,
                             input_qconfig=quantization_config.input_tensors,
                             input_scale=input_scale,
                             input_zero_point=input_zero_point,
                             output_qconfig=quantization_config.output_tensors,
                             output_scale=output_scale,
                             output_zero_point=output_zero_point,
                             reorder=reorder,
                             custom_mode=custom_mode,
                             legacy=legacy)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return ImportOperator.forward(self, input)

    # In the original __init__ function of torch.nn.Linear,
    # the reset_parameters function is called, which takes up a lot of time.
    # This is the reason why inplace ops replacement is slow.
    # Therefore, overload this function in this class to skip the parameter
    # allocation operation, reducing the time of inplace ops replacement.
    def reset_parameters(self) -> None:
        pass

    def func_method(self, input: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]) -> torch.Tensor:
        return torch.nn.functional.linear(input, weight, bias)

    @classmethod
    def from_float(cls,
                   float_module: nn.Linear,
                   reorder: bool,
                   custom_mode: str,
                   quantization_config: QuantizationConfig,
                   legacy: bool = False) -> ImportLinear:
        bias = False if float_module.bias is None else True
        import_linear = cls(in_features=float_module.in_features,
                            out_features=float_module.out_features,
                            device=float_module.weight.device,
                            bias=bias,
                            reorder=reorder,
                            custom_mode=custom_mode,
                            quantization_config=quantization_config,
                            legacy=legacy)

        device = float_module.weight.device
        float_torch_dtype = float_module.weight.dtype

        in_features = float_module.in_features
        out_features = float_module.out_features

        # Initialize weight quantized parameters with correct shape, dtype.
        if quantization_config.weight is not None:
            quant_torch_dtype = quantization_config.weight.dtype.to_torch_packed_dtype()

            pack_method = create_pack_method(
                qscheme=quantization_config.weight.qscheme.value,  # type: ignore[union-attr]
                dtype=quantization_config.weight.dtype.value)

            # Retrieve the quantized weight shape. For example, int4/uint4 does packing on torch.int32.
            weight_shape, scale_shape, zero_point_shape = pack_method.infer_packed_shape(
                unpacked_shape=(out_features, in_features),
                quantization_spec=quantization_config.weight,
                legacy=legacy,
                custom_mode=custom_mode)

            if quantization_config.weight.dtype in INT_QUANT_DTYPES:
                zero_point_parameter = torch.nn.Parameter(torch.empty(zero_point_shape,
                                                                      device=device,
                                                                      dtype=quant_torch_dtype),
                                                          requires_grad=False)

                if custom_mode == "awq":
                    import_linear.qzeros = zero_point_parameter
                else:
                    import_linear.weight_zero_point = zero_point_parameter

            scale_parameter = torch.nn.Parameter(torch.empty(scale_shape, device=device, dtype=float_torch_dtype),
                                                 requires_grad=False)
            weight_parameter = torch.nn.Parameter(torch.empty(weight_shape, device=device, dtype=quant_torch_dtype),
                                                  requires_grad=False)

            if custom_mode == "awq":
                # AWQ models are serialized with the `scales` key.
                import_linear.scales = scale_parameter
                import_linear.qweight = weight_parameter
            else:
                import_linear.weight_scale = scale_parameter
                import_linear.weight = weight_parameter

        # Initialize bias quantized parameters with correct shape, dtype.
        if quantization_config.bias is not None:
            quant_torch_dtype = quantization_config.bias.dtype.to_torch_packed_dtype()

            if quantization_config.bias.qscheme != QSchemeType.per_tensor:
                raise NotImplementedError(
                    "Reloading a quantized model using ImportLinear with the bias quantized per channel or per group is not supported."
                )

            import_linear.bias_scale = torch.nn.Parameter(torch.empty((), device=device, dtype=float_torch_dtype),
                                                          requires_grad=False)
            if quantization_config.bias.dtype in INT_QUANT_DTYPES:
                import_linear.bias_zero_point = torch.nn.Parameter(torch.empty((),
                                                                               device=device,
                                                                               dtype=quant_torch_dtype),
                                                                   requires_grad=False)

        # Initialize input quantized parameters with correct shape, dtype.
        if quantization_config.input_tensors is not None:
            quant_torch_dtype = quantization_config.input_tensors.dtype.to_torch_packed_dtype()

            if quantization_config.input_tensors.is_dynamic:
                raise NotImplementedError(
                    "ImportLinear does not support is_dynamic=True for now. Please open an issue.")
            if quantization_config.input_tensors.qscheme != QSchemeType.per_tensor:
                raise NotImplementedError(
                    "Reloading a quantized model using ImportLinear with the input quantized per channel or per group is not supported. Please open an issue."
                )

            import_linear.input_scale = torch.nn.Parameter(torch.empty((), device=device, dtype=float_torch_dtype),
                                                           requires_grad=False)

            if quantization_config.input_tensors.dtype in INT_QUANT_DTYPES:
                import_linear.input_zero_point = torch.nn.Parameter(torch.empty((),
                                                                                device=device,
                                                                                dtype=quant_torch_dtype),
                                                                    requires_grad=False)

        # Initialize output quantized parameters with correct shape, dtype.
        if quantization_config.output_tensors is not None:
            quant_torch_dtype = quantization_config.output_tensors.dtype.to_torch_packed_dtype()

            if quantization_config.output_tensors.is_dynamic:
                raise NotImplementedError(
                    "ImportLinear does not support is_dynamic=True for now. Please open an issue.")
            if quantization_config.output_tensors.qscheme != QSchemeType.per_tensor:
                raise NotImplementedError(
                    "Reloading a quantized model using ImportLinear with the output quantized per channel or per group is not supported."
                )

            import_linear.output_scale = torch.nn.Parameter(torch.empty((), device=device, dtype=float_torch_dtype),
                                                            requires_grad=False)

            if quantization_config.output_tensors.dtype in INT_QUANT_DTYPES:
                import_linear.output_zero_point = torch.nn.Parameter(torch.empty((),
                                                                                 device=device,
                                                                                 dtype=quant_torch_dtype),
                                                                     requires_grad=False)

        return import_linear
