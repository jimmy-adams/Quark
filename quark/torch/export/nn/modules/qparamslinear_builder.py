#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch
from torch import nn

from quark.torch.export.nn.modules.realquantizer import get_real_quantizer
from quark.torch.quantization.config.config import QLayerConfig, QTensorConfig
from quark.torch.quantization.config.type import QSchemeType
from quark.torch.quantization.inverse_quantizer import is_prequantized_linear
from quark.torch.quantization.nn.modules.quantize_linear import QuantLinear
from quark.torch.utils import create_pack_method

if TYPE_CHECKING:
    from quark.torch.export.nn.modules.qparamslinear import QParamsLinear


class QParamsLinearBuilder(ABC):
    """Abstract builder that defines the construction protocol for QParamsLinear."""

    def build(self, target: QParamsLinear) -> None:
        """Orchestrate the full construction of *target*.

        Steps executed in order:
        1. resolve_device
        2. build_bias
        3. build_quantizers (creates quantizers and weight parameter)
        4. finalize (optional post-processing, e.g. real quantization)
        """
        device = self.resolve_device()
        target.bias = self.build_bias(device)
        self.build_quantizers(target, device)
        self.finalize(target)

    @abstractmethod
    def resolve_device(self) -> torch.device:
        """Determine the device for tensor allocation."""
        ...

    @abstractmethod
    def build_bias(self, device: torch.device) -> nn.Parameter | None:
        """Construct the bias parameter (or ``None``)."""
        ...

    @abstractmethod
    def build_quantizers(self, target: QParamsLinear, device: torch.device) -> None:
        """Create all quantizers and the weight parameter on *target*."""
        ...

    # -- Optional hook --------------------------------------------------------

    def finalize(self, target: QParamsLinear) -> None:
        """Post-construction hook. Subclasses can override it for extra processing."""
        return None


class ExportBuilder(QParamsLinearBuilder):
    """Build :class:`QParamsLinear` from a :class:`QuantLinear` during safetensors export."""

    def __init__(self, source: QuantLinear, reorder: bool, custom_mode: str) -> None:
        self._source = source
        self._reorder = reorder
        self._custom_mode = custom_mode

    def resolve_device(self) -> torch.device:
        source = self._source
        if source.is_prequantized or (source.weight is not None and source.weight.device != torch.device("meta")):
            return source.weight.device
        return source._hf_hook.execution_device

    def build_bias(self, device: torch.device) -> nn.Parameter | None:
        source = self._source
        if source.bias is not None:
            if source.bias.device == torch.device("meta"):
                return nn.Parameter(source._hf_hook.weights_map["bias"].data, requires_grad=False)
            return source.bias
        return None

    def build_quantizers(self, target: QParamsLinear, device: torch.device) -> None:
        float_dtype = torch.float32
        source = self._source

        if source.weight_qspec is not None and source.weight_quantizer is not None:
            target.weight_quantizer = get_real_quantizer(
                qspec=source.weight_qspec,
                quantizer=source.weight_quantizer,
                reorder=self._reorder,
                real_quantized=True,
                device=device,
                float_dtype=float_dtype,
            )

        if source.bias_qspec is not None and source.bias_quantizer is not None:
            target.bias_quantizer = get_real_quantizer(
                qspec=source.bias_qspec,
                quantizer=source.bias_quantizer,
                reorder=self._reorder,
                real_quantized=True,
                device=device,
                float_dtype=float_dtype,
            )

        if source.input_qspec is not None and source.input_quantizer is not None:
            target.input_quantizer = get_real_quantizer(
                qspec=source.input_qspec,
                quantizer=source.input_quantizer,
                reorder=self._reorder,
                real_quantized=False,
                device=device,
                float_dtype=float_dtype,
            )

        if source.output_qspec is not None and source.output_quantizer is not None:
            target.output_quantizer = get_real_quantizer(
                qspec=source.output_qspec,
                quantizer=source.output_quantizer,
                reorder=self._reorder,
                real_quantized=False,
                device=device,
                float_dtype=float_dtype,
            )

    def finalize(self, target: QParamsLinear) -> None:
        float_weight = self._get_float_weight()
        self._real_quantize(target, float_weight)

    def _get_float_weight(self) -> torch.Tensor:
        """Get dequantized weight from QuantLinear for export."""
        source = self._source
        if source.is_prequantized:
            return source._weight_quantizer_inv.dequantize(source.weight)  # type: ignore[union-attr]
        if source.weight is not None and source.weight.device != torch.device("meta"):
            return source.weight
        return source._hf_hook.weights_map["weight"].data

    @staticmethod
    def _real_quantize(target: QParamsLinear, float_weight: torch.Tensor | None = None) -> None:
        """Quantize weight and bias on low-bit datatypes, then pack scale/zero_point."""
        # Quantize weight
        if target.weight_quantizer is not None and target.weight_quantizer.is_dynamic is False:
            if float_weight is not None:
                quantized_weight = target.weight_quantizer.to_real_quantize_params(float_weight)
                del float_weight
            else:
                old_weight = target.weight.data
                target.weight = None  # type: ignore[assignment]
                quantized_weight = target.weight_quantizer.to_real_quantize_params(old_weight)
                del old_weight
            target.weight = nn.Parameter(quantized_weight, requires_grad=False)
        elif float_weight is not None:
            target.weight = nn.Parameter(float_weight, requires_grad=False)

        # Quantize bias
        if target.bias is not None and target.bias_quantizer is not None and target.bias_quantizer.is_dynamic is False:
            old_bias = target.bias.data
            target.bias = None  # type: ignore[assignment]
            quantized_bias = target.bias_quantizer.to_real_quantize_params(old_bias)
            del old_bias
            target.bias = nn.Parameter(quantized_bias, requires_grad=False)

        # Pack scale and zero_point for all quantizers
        ExportBuilder._pack_quantizer_info(target)

    @staticmethod
    def _pack_quantizer_info(target: QParamsLinear) -> None:
        """Pack scale and zero_point for all quantizers on *target*."""
        for quantizer in (
            target.weight_quantizer,
            target.bias_quantizer,
            target.input_quantizer,
            target.output_quantizer,
        ):
            if quantizer is not None:
                quantizer.maybe_convert_and_transpose_scale()
                quantizer.pack_zero_point()


class ImportBuilder(QParamsLinearBuilder):
    """Build :class:`QParamsLinear` from ``nn.Linear`` (or pre-quantized subclass) during model import."""

    def __init__(
        self,
        source: nn.Linear,
        reorder: bool,
        custom_mode: str,
        quantization_config: QLayerConfig,
    ) -> None:
        self._source = source
        self._reorder = reorder
        self._custom_mode = custom_mode
        self._quantization_config = quantization_config

    def resolve_device(self) -> torch.device:
        source = self._source
        is_prequant = is_prequantized_linear(source)

        if is_prequant and hasattr(source, "weight_packed") and source.weight_packed is not None:
            return source.weight_packed.device
        if hasattr(source, "weight") and source.weight is not None:
            return source.weight.device
        raise ValueError(
            f"Cannot determine device from source module {type(source).__name__}: "
            "neither weight_packed nor weight is available."
        )

    def build_bias(self, device: torch.device) -> nn.Parameter | None:
        source = self._source
        if source.bias is None:
            return None

        is_prequant = is_prequantized_linear(source)
        if is_prequant:
            return torch.nn.Parameter(source.bias.detach().clone(), requires_grad=False)
        return torch.nn.Parameter(
            torch.empty((source.out_features,), device=device, dtype=torch.float32),
            requires_grad=False,
        )

    def build_quantizers(self, target: QParamsLinear, device: torch.device) -> None:
        float_dtype = torch.float32
        source = self._source
        quantization_config = self._quantization_config

        if quantization_config.weight is not None:
            weight_configs = (
                [quantization_config.weight]
                if not isinstance(quantization_config.weight, list)
                else quantization_config.weight
            )
            assert all(weight_spec.is_dynamic is not True for weight_spec in weight_configs), (
                "Dynamic quantization is not supported for weight in `QParamsLinear`, "
                "got quantization_config.weight.is_dynamic=True."
            )
            self._build_weight_quantizer_from_config(
                target,
                source.out_features,
                source.in_features,
                quantization_config.weight,
                self._reorder,
                device,
                float_dtype,
            )
        else:
            target.weight = torch.nn.Parameter(
                torch.empty((source.out_features, source.in_features), device=device, dtype=float_dtype),
                requires_grad=False,
            )

        self._build_other_quantizers_from_config(
            target,
            quantization_config,
            self._reorder,
            device,
            float_dtype,
        )

    def _build_weight_quantizer_from_config(
        self,
        target: QParamsLinear,
        out_features: int,
        in_features: int,
        weight_spec: QTensorConfig | list[QTensorConfig],
        reorder: bool,
        device: torch.device,
        float_dtype: torch.dtype,
    ) -> None:
        """Create weight quantizer and weight placeholder from *weight_spec*."""
        weight_specs = [weight_spec] if not isinstance(weight_spec, list) else weight_spec

        weight_shapes: list[tuple[int, ...]] = []
        scale_shapes: list[tuple[int, ...]] = []
        zero_point_shapes: list[tuple[int, ...]] = []
        quantized_torch_dtypes: list[torch.dtype] = []
        last_tensor_quantizer_index = 0

        for spec_index, spec in enumerate(weight_specs):
            if not spec.is_scale_quant:
                last_tensor_quantizer_index = spec_index

            quantized_torch_dtype = spec.dtype.to_torch_packed_dtype()
            pack_method = create_pack_method(
                qscheme=spec.qscheme.value,  # type: ignore[union-attr]
                dtype=spec.dtype.value,
            )

            # For scale quant, the quantized tensor is the scale of the previous quantizer
            unpacked_shape: tuple[int, ...] = (
                (out_features, in_features) if not spec.is_scale_quant else scale_shapes[spec_index - 1]
            )
            weight_shape, scale_shape, zero_point_shape = pack_method.infer_packed_shape(
                unpacked_shape=unpacked_shape,
                quantization_spec=spec,
                legacy=False,
                custom_mode=target._custom_mode,
            )
            weight_shapes.append(weight_shape)
            scale_shapes.append(scale_shape)
            zero_point_shapes.append(zero_point_shape)
            quantized_torch_dtypes.append(quantized_torch_dtype)

        final_weight_shape = weight_shapes[last_tensor_quantizer_index]
        final_quantized_dtype = quantized_torch_dtypes[last_tensor_quantizer_index]
        target.weight = torch.nn.Parameter(
            torch.empty(final_weight_shape, device=device, dtype=final_quantized_dtype),
            requires_grad=False,
        )

        scale_shape_for_quantizer: tuple[int, ...] | list[tuple[int, ...]] = (
            scale_shapes[0] if isinstance(weight_spec, QTensorConfig) else scale_shapes
        )
        zero_point_shape_for_quantizer: tuple[int, ...] | list[tuple[int, ...]] = (
            zero_point_shapes[0] if isinstance(weight_spec, QTensorConfig) else zero_point_shapes
        )
        target.weight_quantizer = get_real_quantizer(
            qspec=weight_spec,
            quantizer=None,
            reorder=reorder,
            real_quantized=True,
            device=device,
            scale_shape=scale_shape_for_quantizer,
            zero_point_shape=zero_point_shape_for_quantizer,
            float_dtype=float_dtype,
        )

    def _build_other_quantizers_from_config(
        self,
        target: QParamsLinear,
        quantization_config: QLayerConfig,
        reorder: bool,
        device: torch.device,
        float_dtype: torch.dtype,
    ) -> None:
        """Create bias / input / output quantizers from *quantization_config*."""
        if quantization_config.bias is not None:
            self._create_and_set_quantizer(
                target,
                "bias",
                quantization_config.bias,
                reorder,
                device,
                float_dtype,
                real_quantized=True,
            )

        if quantization_config.input_tensors is not None:
            self._create_and_set_quantizer(
                target,
                "input",
                quantization_config.input_tensors,
                reorder,
                device,
                float_dtype,
                real_quantized=False,
            )

        if quantization_config.output_tensors is not None:
            self._create_and_set_quantizer(
                target,
                "output",
                quantization_config.output_tensors,
                reorder,
                device,
                float_dtype,
                real_quantized=False,
            )

    @staticmethod
    def _create_and_set_quantizer(
        target: QParamsLinear,
        quantizer_name: str,
        spec: QTensorConfig | list[QTensorConfig],
        reorder: bool,
        device: torch.device,
        float_dtype: torch.dtype,
        *,
        real_quantized: bool,
    ) -> None:
        """Validate, create, and assign a single quantizer on *target*."""
        specs_list: list[QTensorConfig] = [spec] if not isinstance(spec, list) else spec
        error_message = (
            f"Reloading a quantized model using QParamsLinear with the {quantizer_name} "
            "static quantized per channel or per group is not supported. "
            "Please open an issue."
        )
        assert all(
            tensor_spec.qscheme == QSchemeType.per_tensor or tensor_spec.is_dynamic for tensor_spec in specs_list
        ), error_message

        quantizer = get_real_quantizer(
            qspec=spec,
            quantizer=None,
            reorder=reorder,
            real_quantized=real_quantized,
            device=device,
            float_dtype=float_dtype,
        )

        if quantizer_name == "bias" and hasattr(quantizer, "transpose_scale"):
            quantizer.transpose_scale = False  # type: ignore[union-attr]

        if quantizer_name == "weight":
            target.weight_quantizer = quantizer
        elif quantizer_name == "bias":
            target.bias_quantizer = quantizer
        elif quantizer_name == "input":
            target.input_quantizer = quantizer
        elif quantizer_name == "output":
            target.output_quantizer = quantizer


def create_builder(
    source: nn.Module,
    reorder: bool,
    custom_mode: str,
    quantization_config: QLayerConfig | None = None,
) -> QParamsLinearBuilder:
    """Select and create the appropriate builder for the given *source* module.

    Args:
        source: The source module (QuantLinear for export, nn.Linear for import).
        reorder: Whether to reorder parameters (derived from pack_method).
        custom_mode: Custom export mode string (e.g. ``"awq"``).
        quantization_config: Required for import path; must be ``None`` for export.

    Returns:
        A :class:`QParamsLinearBuilder` instance ready to call :meth:`build`.

    Raises:
        ValueError: If no builder matches the given combination of source type
            and quantization_config.
    """
    if isinstance(source, QuantLinear) and quantization_config is None:
        return ExportBuilder(source, reorder, custom_mode)
    if isinstance(source, nn.Linear) and quantization_config is not None:
        return ImportBuilder(source, reorder, custom_mode, quantization_config)
    raise ValueError(
        f"No builder available for source type {type(source).__name__} "
        f"with quantization_config={'provided' if quantization_config is not None else 'None'}. "
        "Expected QuantLinear (without config) for export or nn.Linear (with config) for import."
    )
