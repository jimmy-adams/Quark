#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Support quantization for vLLM layers."""

import contextvars
from typing import Any

__all__ = [
    "VLLM_MOE_EXPERTS_PATTERN",
    "QKVOutputObserverQuantizer",
    "adapt_kv_cache_pattern_for_vllm",
    "adapt_layer_patterns_for_vllm",
    "calibrate_moe_weight_params",
    "get_current_vllm_config_or_none",
    "register_vllm_quantization_plugins",
]

import torch

from quark.common.utils.log import ScreenLogger  # type: ignore[import-not-found]
from quark.torch.quantization import model_transformation
from quark.torch.quantization.config.config import QLayerConfig
from quark.torch.quantization.config.type import Dtype
from quark.torch.quantization.nn.modules.mixin import QuantMixin
from quark.torch.quantization.tensor_quantize import FakeQuantizeBase, ScaledFakeQuantize, SequentialQuantize

logger = ScreenLogger(__name__)

try:
    import vllm.model_executor.layers.fused_moe.fused_moe as vllm_fused_moe
    import vllm.model_executor.layers.fused_moe.layer as vllm_fused_moe_layer
    import vllm.model_executor.layers.fused_moe.shared_fused_moe as vllm_shared_fused_moe
    import vllm.model_executor.layers.linear as vllm_linear
    from vllm.config import get_current_vllm_config_or_none

    VLLM_AVAILABLE = True
except ImportError:
    vllm_fused_moe = None
    vllm_linear = None
    vllm_fused_moe_layer = None
    vllm_shared_fused_moe = None
    get_current_vllm_config_or_none = None
    VLLM_AVAILABLE = False
    logger.warning("vLLM is not available. vLLM quantization plugins will not be loaded.")

# =============================================================================
# HF -> vLLM Pattern Mapping
# =============================================================================

# layer_quant_config: HF proj -> vLLM pattern(s). One HF pattern may map to multiple vLLM patterns
# (e.g. gate_proj/up_proj -> gate_up_proj for dense MLP AND *experts* for MoE).
# vLLM MoE layers (FusedMoE/SharedFusedMoE) are named mlp.experts, not gate_up_proj.
VLLM_LAYER_PATTERN_MAP: list[tuple[tuple[str, ...], tuple[str, ...]]] = [
    (("q_proj", "k_proj", "v_proj"), ("qkv_proj",)),
    (("gate_proj", "up_proj", "gate_up_proj"), ("gate_up_proj", "*experts*")),
]
VLLM_MOE_EXPERTS_PATTERN = "*experts*"

# kv_cache_quant_config: Quark（*k_proj, *v_proj）-> vLLM qkv_proj only
# Use *qkv_proj to avoid matching o_proj (which would wrongly apply full fp8 quant to attention output)
VLLM_KV_CACHE_PATTERN_MAP: list[tuple[tuple[str, ...], str]] = [
    (("k_proj", "v_proj", "qkv_proj"), "*qkv_proj"),
]

# Context for Quark MoE a2 quantizer injection. QuantVLLMFusedMoE sets (a2_quantizer, counter).
# invoke_fused_moe_triton_kernel patch uses top_k==1 to detect a2 path and apply quantizer.
_quark_moe_a2_ctx: contextvars.ContextVar[Any] = contextvars.ContextVar("quark_moe_a2", default=None)
_orig_invoke_fused_moe_triton_kernel: Any = None


def _patched_invoke_fused_moe_triton_kernel(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    A_scale: Any,
    B_scale: Any,
    topk_weights: Any,
    sorted_token_ids: Any,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    top_k: int,
    config: dict[str, Any],
    compute_type: Any,
    use_fp8_w8a8: bool,
    use_int8_w8a8: bool,
    use_int8_w8a16: bool,
    use_int4_w4a16: bool,
    per_channel_quant: bool,
    block_shape: Any = None,
    B_bias: Any = None,
) -> None:
    """Wrapper around invoke_fused_moe_triton_kernel. Apply a2 quant when top_k==1."""
    try:
        data = _quark_moe_a2_ctx.get()
    except LookupError:
        data = None
    if data is not None:
        a2_quantizer = data[0] if isinstance(data, (tuple, list)) else data
        if top_k == 1 and a2_quantizer is not None:
            A = a2_quantizer(A)
    return _orig_invoke_fused_moe_triton_kernel(
        A,
        B,
        C,
        A_scale,
        B_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight,
        top_k,
        config,
        compute_type,
        use_fp8_w8a8,
        use_int8_w8a8,
        use_int8_w8a16,
        use_int4_w4a16,
        per_channel_quant,
        block_shape,
        B_bias,
    )


def _install_quark_moe_a2_patch() -> None:
    """Patch vLLM invoke_fused_moe_triton_kernel to inject a2 quantizer when top_k==1.
    Use top_k to distinguish: top_k>1 = w1/a1 path, top_k==1 = w2/a2 path.
    """
    if vllm_fused_moe is None:
        return
    global _orig_invoke_fused_moe_triton_kernel
    _orig_invoke_fused_moe_triton_kernel = vllm_fused_moe.invoke_fused_moe_triton_kernel
    vllm_fused_moe.invoke_fused_moe_triton_kernel = _patched_invoke_fused_moe_triton_kernel


def adapt_layer_patterns_for_vllm(pattern: str) -> tuple[str, ...]:
    """HF pattern -> vLLM pattern(s). Returns all patterns that should match vLLM layer names.
    Linear: one-to-one (e.g. *q_proj* -> *qkv_proj*). MoE: gate_proj/up_proj also need *experts*."""
    for keys, vllm_patterns in VLLM_LAYER_PATTERN_MAP:
        if any(k in pattern for k in keys):
            primary = vllm_patterns[0]
            for k in keys:
                pattern = pattern.replace(k, primary)
            return (pattern,) + vllm_patterns[1:]
    return ()


def adapt_kv_cache_pattern_for_vllm(pattern: str) -> str | None:
    """HF pattern -> vLLM pattern (for kv_cache_quant_config)."""
    for keys, vllm_pattern in VLLM_KV_CACHE_PATTERN_MAP:
        if any(k in pattern for k in keys):
            return vllm_pattern
    return None


class FakeQuantLinearMethod:
    """Apply Quark fake quantization around vLLM's linear quant_method."""

    def __init__(self, original_quant_method: Any, quant_layer: Any) -> None:
        self.original_quant_method = original_quant_method
        self.quant_layer = quant_layer

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.quant_layer.get_quant_input(x)
        if bias is not None:
            bias = self.quant_layer.get_quant_bias(bias)

        # Only quantize weight if quantizer exists and params are not frozen (dynamic weight)
        # For static weight, weight is already quantized during freeze, so we skip quantization
        if self.quant_layer.weight_quantizer is not None and not self.quant_layer.weight_quantizer.frozen_params:
            original_weight = layer.weight
            quantized_weight = self.quant_layer.get_quant_weight(layer.weight)
            if isinstance(original_weight, torch.nn.Parameter) and not isinstance(quantized_weight, torch.nn.Parameter):
                quantized_weight = torch.nn.Parameter(quantized_weight, requires_grad=original_weight.requires_grad)
            layer.weight = quantized_weight
            output = self.original_quant_method.apply(layer, x, bias)
            layer.weight = original_weight
        else:
            output = self.original_quant_method.apply(layer, x, bias)

        output = self.quant_layer.get_quant_output(output)
        return output


class QuantVLLMParallelLinearBase(QuantMixin):
    """Mixin for vLLM parallel linear layers using Quark quantizers."""

    quant_method: Any  # From vLLM base; set by from_float

    def __init__(
        self,
        *args: Any,
        quant_config: QLayerConfig | None = None,
        device: torch.device | None = None,
        **kwargs: Any,
    ) -> None:
        if not hasattr(self, "_parameters"):
            super().__init__()
        self._quant_config = quant_config
        self._device = device if device is not None else torch.device("cuda")
        self._quantizer_initialized = False

    def _init_quantizers(self) -> None:
        if self._quantizer_initialized or self._quant_config is None:
            return
        self.init_quantizer(self._quant_config, self._device)
        self._quantizer_initialized = True

        quant_meth = getattr(self, "quant_method", None)
        if quant_meth is not None and not isinstance(quant_meth, FakeQuantLinearMethod):
            self._original_quant_method = quant_meth
            self.quant_method = FakeQuantLinearMethod(quant_meth, self)

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        self._init_quantizers()
        return super().forward(input_)


class QuantVLLMFusedMoE(QuantMixin):
    """Wrapper for vLLM FusedMoE that applies fake quant to w13_weight and w2_weight.
    Extends QuantMixin, custom freeze() handles _w13_weight_quantizer / _w2_weight_quantizer."""

    def __init__(
        self,
        inner: vllm_fused_moe_layer.FusedMoE,
        layer_quant_config: QLayerConfig,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.add_module("_moe_inner", inner)
        self._quant_config = layer_quant_config
        self._device = device if device is not None else torch.device("cuda")
        self._quantizer_initialized = False
        self._a1_input_quantizer: FakeQuantizeBase | SequentialQuantize | None = None
        self._a2_input_quantizer: FakeQuantizeBase | SequentialQuantize | None = None
        self._w13_weight_quantizer: FakeQuantizeBase | SequentialQuantize | None = None
        self._w2_weight_quantizer: FakeQuantizeBase | SequentialQuantize | None = None
        self._freeze_weight_target: str | None = None  # "w13"|"w2", for named_modules + weight with api.py freeze
        self._init_moe_quantizers()  # Init immediately; MoE may use custom op during calibration bypassing forward

    @property
    def _inner(self) -> vllm_fused_moe_layer.FusedMoE:
        return self._modules["_moe_inner"]

    def __getattr__(self, name: str) -> Any:
        _own = (
            "_quant_config",
            "_device",
            "_quantizer_initialized",
            "_a1_input_quantizer",
            "_a2_input_quantizer",
            "_w13_weight_quantizer",
            "_w2_weight_quantizer",
            "_moe_inner",
            "_freeze_weight_target",
        )
        if name in _own:
            return super().__getattribute__(name)
        # api.py _calibrate_all_params expects these; MoE has none, return None to avoid delegating to _inner
        if name in ("_weight_quantizer", "_bias_quantizer"):
            return None
        return getattr(self._inner, name)

    def _init_moe_quantizers(self) -> None:
        if self._quantizer_initialized or self._quant_config is None:
            return
        qcls = FakeQuantizeBase.get_fake_quantize
        in_spec = getattr(self._quant_config, "input_tensors", None)
        if isinstance(in_spec, list) and len(in_spec) >= 2:
            a1_spec, a2_spec = in_spec[0], in_spec[1]
        elif in_spec is not None:
            a1_spec = a2_spec = in_spec
        else:
            a1_spec = a2_spec = None
        self._a1_input_quantizer = qcls(a1_spec, self._device) if a1_spec is not None else None
        self._a2_input_quantizer = qcls(a2_spec, self._device) if a2_spec is not None else None
        w_spec = getattr(self._quant_config, "weight", None)
        if w_spec is not None:
            w13_q = qcls(w_spec, self._device)
            w2_q = qcls(w_spec, self._device)
            self._w13_weight_quantizer = w13_q
            self._w2_weight_quantizer = w2_q
        else:
            w13_q = None
            w2_q = None
            self._w13_weight_quantizer = None
            self._w2_weight_quantizer = None
        self._quantizer_initialized = True

    def _get_moe_quantizers(self) -> tuple[Any, Any, Any, Any]:
        """Get quantizers directly from _modules/__dict__ to avoid __getattr__ bypassing nn.Module's _modules lookup."""
        mods = object.__getattribute__(self, "_modules")
        d = object.__getattribute__(self, "__dict__")
        a1 = mods.get("_a1_input_quantizer") or d.get("_a1_input_quantizer")
        a2 = mods.get("_a2_input_quantizer") or d.get("_a2_input_quantizer")
        w13 = mods.get("_w13_weight_quantizer") or d.get("_w13_weight_quantizer")
        w2 = mods.get("_w2_weight_quantizer") or d.get("_w2_weight_quantizer")
        return a1, a2, w13, w2

    def _apply_fake_quant_and_forward(
        self,
        fn: str,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Apply fake quant to input/w13/w2 then call inner's fn (forward or forward_impl)."""
        self._init_moe_quantizers()
        a1_quant, a2_quant, w13_quant, w2_quant = self._get_moe_quantizers()
        orig_w13 = self._inner.w13_weight
        orig_w2 = self._inner.w2_weight

        if a1_quant is not None:
            hidden_states = a1_quant(hidden_states)

        a2_token = None
        if a2_quant is not None:
            a2_token = _quark_moe_a2_ctx.set((a2_quant, [0]))
        try:
            if w13_quant is not None and not getattr(w13_quant, "frozen_params", False):
                quant_w13 = w13_quant(orig_w13)
                self._inner.w13_weight = torch.nn.Parameter(quant_w13, requires_grad=orig_w13.requires_grad)
            if w2_quant is not None and not getattr(w2_quant, "frozen_params", False):
                quant_w2 = w2_quant(orig_w2)
                self._inner.w2_weight = torch.nn.Parameter(quant_w2, requires_grad=orig_w2.requires_grad)
            inner_fn = getattr(self._inner, fn)
            return inner_fn(hidden_states, router_logits)
        finally:
            self._inner.w13_weight = orig_w13
            self._inner.w2_weight = orig_w2
            if a2_token is not None:
                _quark_moe_a2_ctx.reset(a2_token)

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return self._apply_fake_quant_and_forward("forward", hidden_states, router_logits)

    def forward_impl(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """moe_forward custom op calls forward_impl; apply fake quant here too."""
        return self._apply_fake_quant_and_forward("forward_impl", hidden_states, router_logits)

    def named_modules(
        self,
        memo: set[torch.nn.Module] | None = None,
        prefix: str = "",
        remove_duplicate: bool = True,
    ) -> Any:
        """Set _freeze_weight_target before yielding each quantizer for weight / get_quant_weight."""
        for name, mod in super().named_modules(memo=memo, prefix=prefix, remove_duplicate=remove_duplicate):
            if "_w13_weight_quantizer" in name:
                self._freeze_weight_target = "w13"
            elif "_w2_weight_quantizer" in name:
                self._freeze_weight_target = "w2"
            else:
                self._freeze_weight_target = None
            yield name, mod

    @property
    def weight(self) -> torch.Tensor:
        """api.py freeze needs module.weight; map to w13 or w2 (from _freeze_weight_target set by named_modules)."""
        target = getattr(self, "_freeze_weight_target", None)
        if target == "w13":
            return self._inner.w13_weight
        if target == "w2":
            return self._inner.w2_weight
        raise AttributeError("QuantVLLMFusedMoE.weight only available when freeze handles _w13/_w2_weight_quantizer")

    def get_quant_weight(self, x: torch.Tensor) -> torch.Tensor:
        """Called by api.py freeze; select quantizer based on x."""
        w13 = self._inner.w13_weight
        w2 = self._inner.w2_weight
        _, _, q13, q2 = self._get_moe_quantizers()
        if x is w13 and q13 is not None and not getattr(q13, "frozen_params", False):
            return q13(x)
        if x is w2 and q2 is not None and not getattr(q2, "frozen_params", False):
            return q2(x)
        return x

    def freeze(self, quantize: bool = True) -> None:
        """QuantMoe freeze: handle _a1_input_quantizer / _a2_input_quantizer / _w13_weight_quantizer / _w2_weight_quantizer.
        w13/w2 baked into inner weight and converted to FrozenFakeQuantize."""
        self._init_moe_quantizers()
        in_q, a2_q, w13_q, w2_q = self._get_moe_quantizers()
        with torch.no_grad():
            # _a1_input_quantizer / _a2_input_quantizer: usually dynamic, convert to FrozenFakeQuantize
            if in_q is not None:
                self._a1_input_quantizer = in_q.to_frozen_module(
                    frozen_params=quantize and not getattr(in_q, "is_dynamic", True)
                )
            if a2_q is not None:
                self._a2_input_quantizer = a2_q.to_frozen_module(
                    frozen_params=quantize and not getattr(a2_q, "is_dynamic", True)
                )
            # _w13_weight_quantizer / _w2_weight_quantizer: bake into inner weight
            if w13_q is not None and getattr(w13_q, "scale", None) is not None:
                if quantize:
                    self._inner.w13_weight.data.copy_(w13_q(self._inner.w13_weight))
                self._w13_weight_quantizer = w13_q.to_frozen_module(frozen_params=quantize)
            if w2_q is not None and getattr(w2_q, "scale", None) is not None:
                if quantize:
                    self._inner.w2_weight.data.copy_(w2_q(self._inner.w2_weight))
                self._w2_weight_quantizer = w2_q.to_frozen_module(frozen_params=quantize)

    def freeze_moe_quantizers(self) -> None:
        self.freeze(quantize=True)

    @classmethod
    def from_float(
        cls,
        float_module: vllm_fused_moe_layer.FusedMoE,
        layer_quant_config: QLayerConfig,
        device: torch.device | None = None,
        **kwargs: Any,
    ) -> "QuantVLLMFusedMoE":
        if device is None:
            device = float_module.w13_weight.device if hasattr(float_module, "w13_weight") else torch.device("cuda")
        return cls(
            inner=float_module,
            layer_quant_config=layer_quant_config,
            device=device,
        )


if VLLM_AVAILABLE:

    class QKVOutputObserverQuantizer(torch.nn.Module):
        """Observer-only quantizer for QKV output. Splits output to observe K and V for KV cache scales.

        Calibration: observes K and V parts, computes k_scale and v_scale.
        Inference: disabled, passes through unchanged.
        """

        def __init__(
            self,
            output_sizes: list[int],
            output_spec: Any,
            device: torch.device,
        ) -> None:
            super().__init__()
            self.output_sizes = output_sizes  # [q_size, k_size, v_size]
            self._enabled = True  # Disabled at inference by fakequant_worker
            self.k_quantizer = FakeQuantizeBase.get_fake_quantize(output_spec, device)
            self.v_quantizer = FakeQuantizeBase.get_fake_quantize(output_spec, device)
            self.k_quantizer.disable_fake_quant()
            self.v_quantizer.disable_fake_quant()

        def enable(self, enabled: bool = True) -> None:
            self._enabled = enabled

        def disable(self) -> None:
            self._enabled = False

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if not self._enabled:
                return x
            q_size, k_size, v_size = self.output_sizes[0], self.output_sizes[1], self.output_sizes[2]
            k_part = x[..., q_size : q_size + k_size].contiguous()
            v_part = x[..., q_size + k_size : q_size + k_size + v_size].contiguous()
            _ = self.k_quantizer(k_part)
            _ = self.v_quantizer(v_part)
            return x

        @property
        def k_scale(self) -> torch.Tensor | None:
            return getattr(self.k_quantizer, "scale", None)

        @property
        def v_scale(self) -> torch.Tensor | None:
            return getattr(self.v_quantizer, "scale", None)

    class QuantVLLMRowParallelLinear(QuantVLLMParallelLinearBase, vllm_linear.RowParallelLinear):
        """Quantized version of vLLM RowParallelLinear."""

        def __init__(
            self,
            *args: Any,
            quant_config: QLayerConfig | None = None,
            device: torch.device | None = None,
            **kwargs: Any,
        ) -> None:
            vllm_quant_config = kwargs.pop("quant_config", None)
            quark_quant_config = kwargs.pop("quark_quant_config", quant_config)
            vllm_linear.RowParallelLinear.__init__(self, *args, quant_config=vllm_quant_config, **kwargs)
            QuantVLLMParallelLinearBase.__init__(self, *args, quant_config=quark_quant_config, device=device, **kwargs)

        @classmethod
        def from_float(
            cls,
            float_module: vllm_linear.RowParallelLinear,
            layer_quant_config: QLayerConfig,
            device: torch.device | None = None,
            **kwargs: Any,
        ) -> "QuantVLLMRowParallelLinear":
            if device is None:
                device = float_module.weight.device if hasattr(float_module, "weight") else torch.device("cuda")

            init_kwargs = {
                "input_size": float_module.input_size,
                "output_size": float_module.output_size,
                "bias": float_module.bias is not None,
                "skip_bias_add": float_module.skip_bias_add,
                "params_dtype": float_module.params_dtype,
                "quant_config": None,
                "quark_quant_config": layer_quant_config,
                "prefix": float_module.prefix,
                "return_bias": float_module.return_bias,
                "disable_tp": float_module.disable_tp,
                "device": device,
            }
            if hasattr(float_module, "input_is_parallel"):
                init_kwargs["input_is_parallel"] = float_module.input_is_parallel
            if hasattr(float_module, "reduce_results"):
                init_kwargs["reduce_results"] = float_module.reduce_results

            quant_layer = cls(**init_kwargs)
            if hasattr(float_module, "weight"):
                quant_layer.weight = float_module.weight
            if hasattr(float_module, "bias") and float_module.bias is not None:
                quant_layer.bias = float_module.bias
            if hasattr(float_module, "quant_method"):
                quant_layer.quant_method = float_module.quant_method

            quant_layer._init_quantizers()
            return quant_layer

    class QuantVLLMColumnParallelLinear(QuantVLLMParallelLinearBase, vllm_linear.ColumnParallelLinear):
        """Quantized version of vLLM ColumnParallelLinear."""

        def __init__(
            self,
            *args: Any,
            quant_config: QLayerConfig | None = None,
            device: torch.device | None = None,
            **kwargs: Any,
        ) -> None:
            vllm_quant_config = kwargs.pop("quant_config", None)
            quark_quant_config = kwargs.pop("quark_quant_config", quant_config)
            vllm_linear.ColumnParallelLinear.__init__(self, *args, quant_config=vllm_quant_config, **kwargs)
            QuantVLLMParallelLinearBase.__init__(self, *args, quant_config=quark_quant_config, device=device, **kwargs)

        @classmethod
        def from_float(
            cls,
            float_module: vllm_linear.ColumnParallelLinear,
            layer_quant_config: QLayerConfig,
            device: torch.device | None = None,
            **kwargs: Any,
        ) -> "QuantVLLMColumnParallelLinear":
            if device is None:
                device = float_module.weight.device if hasattr(float_module, "weight") else torch.device("cuda")

            init_kwargs = {
                "input_size": float_module.input_size,
                "output_size": float_module.output_size,
                "bias": float_module.bias is not None,
                "quark_quant_config": layer_quant_config,
                "device": device,
                "skip_bias_add": float_module.skip_bias_add,
                "params_dtype": float_module.params_dtype,
                "quant_config": None,
                "prefix": float_module.prefix,
                "return_bias": float_module.return_bias,
                "gather_output": float_module.gather_output,
                "disable_tp": float_module.disable_tp,
            }

            quant_layer = cls(**init_kwargs)
            if hasattr(float_module, "weight"):
                quant_layer.weight = float_module.weight
            if hasattr(float_module, "bias") and float_module.bias is not None:
                quant_layer.bias = float_module.bias
            if hasattr(float_module, "quant_method"):
                quant_layer.quant_method = float_module.quant_method

            quant_layer._init_quantizers()
            return quant_layer

    class QuantVLLMMergedColumnParallelLinear(QuantVLLMParallelLinearBase, vllm_linear.MergedColumnParallelLinear):
        """Quantized version of vLLM MergedColumnParallelLinear."""

        def __init__(
            self,
            *args: Any,
            quant_config: QLayerConfig | None = None,
            device: torch.device | None = None,
            **kwargs: Any,
        ) -> None:
            vllm_quant_config = kwargs.pop("quant_config", None)
            quark_quant_config = kwargs.pop("quark_quant_config", quant_config)
            vllm_linear.MergedColumnParallelLinear.__init__(self, *args, quant_config=vllm_quant_config, **kwargs)
            QuantVLLMParallelLinearBase.__init__(self, *args, quant_config=quark_quant_config, device=device, **kwargs)

        @classmethod
        def from_float(
            cls,
            float_module: vllm_linear.MergedColumnParallelLinear,
            layer_quant_config: QLayerConfig,
            device: torch.device | None = None,
            **kwargs: Any,
        ) -> "QuantVLLMMergedColumnParallelLinear":
            if device is None:
                device = float_module.weight.device if hasattr(float_module, "weight") else torch.device("cuda")

            init_kwargs = {
                "input_size": float_module.input_size,
                "output_sizes": float_module.output_sizes,
                "bias": float_module.bias is not None,
                "quark_quant_config": layer_quant_config,
                "device": device,
                "skip_bias_add": float_module.skip_bias_add,
                "params_dtype": float_module.params_dtype,
                "quant_config": None,
                "prefix": float_module.prefix,
                "return_bias": float_module.return_bias,
                "gather_output": getattr(float_module, "gather_output", False),
                "disable_tp": float_module.disable_tp,
            }

            quant_layer = cls(**init_kwargs)
            if hasattr(float_module, "weight"):
                quant_layer.weight = float_module.weight
            if hasattr(float_module, "bias") and float_module.bias is not None:
                quant_layer.bias = float_module.bias
            if hasattr(float_module, "quant_method"):
                quant_layer.quant_method = float_module.quant_method

            quant_layer._init_quantizers()
            return quant_layer

    class QuantVLLMQKVParallelLinear(QuantVLLMParallelLinearBase, vllm_linear.QKVParallelLinear):
        """Quantized version of vLLM QKVParallelLinear.

        When kv_cache_quant_config applies: adds observer-only output quantizer for K/V scales.
        Inference: output quantizer is disabled.
        """

        def __init__(
            self,
            *args: Any,
            quant_config: QLayerConfig | None = None,
            device: torch.device | None = None,
            **kwargs: Any,
        ) -> None:
            vllm_quant_config = kwargs.pop("quant_config", None)
            quark_quant_config = kwargs.pop("quark_quant_config", quant_config)
            vllm_linear.QKVParallelLinear.__init__(self, *args, quant_config=vllm_quant_config, **kwargs)
            QuantVLLMParallelLinearBase.__init__(self, *args, quant_config=quark_quant_config, device=device, **kwargs)

        def _init_quantizers(self) -> None:
            """Override: when quant_config.output_tensors has fp8 (from kv_cache_quant_config),
            enable QKVOutputObserverQuantizer for output (K/V scale extraction).
            Weight/input/bias quantization remain enabled. Config comes from fakequant_worker
            which sets kv_cache_quant_config when vLLM --kv-cache-dtype fp8."""
            if self._quantizer_initialized or self._quant_config is None:
                return
            QuantMixin.init_quantizer(self, self._quant_config, self._device)

            # Check quant_config.output_tensors for fp8 -> use QKVOutputObserverQuantizer
            use_kv_output_observer = False
            output_spec = None
            output_tensors = getattr(self._quant_config, "output_tensors", None)
            if output_tensors is not None:
                first_spec = (
                    output_tensors[0] if isinstance(output_tensors, list) and output_tensors else output_tensors
                )
                if hasattr(first_spec, "dtype") and first_spec.dtype in (
                    Dtype.fp8_e4m3,
                    Dtype.fp8_e5m2,
                ):
                    use_kv_output_observer = True
                    output_spec = (
                        output_tensors[0] if isinstance(output_tensors, list) and output_tensors else output_tensors
                    )
                    if hasattr(output_spec, "to_quantization_spec"):
                        output_spec = output_spec.to_quantization_spec()

            if use_kv_output_observer:
                self._output_qspec = output_spec
                op_sizes = getattr(self, "output_partition_sizes", None)
                sizes = op_sizes if op_sizes and len(op_sizes) >= 3 else self.output_sizes
                self._output_quantizer = QKVOutputObserverQuantizer(
                    output_sizes=sizes,  # Each worker gets partitioned output only, otherwise out-of-bounds
                    output_spec=output_spec,
                    device=self._device,
                )
            self._quantizer_initialized = True
            quant_meth = getattr(self, "quant_method", None)
            if quant_meth is not None and not isinstance(quant_meth, FakeQuantLinearMethod):
                self._original_quant_method = quant_meth
                self.quant_method = FakeQuantLinearMethod(quant_meth, self)

        @classmethod
        def from_float(
            cls,
            float_module: vllm_linear.QKVParallelLinear,
            layer_quant_config: QLayerConfig,
            device: torch.device | None = None,
            **kwargs: Any,
        ) -> "QuantVLLMQKVParallelLinear":
            if device is None:
                device = float_module.weight.device if hasattr(float_module, "weight") else torch.device("cuda")

            init_kwargs = {
                "hidden_size": float_module.hidden_size,
                "head_size": float_module.head_size,
                "total_num_heads": float_module.total_num_heads,
                "total_num_kv_heads": float_module.total_num_kv_heads,
                "bias": float_module.bias is not None,
                "quark_quant_config": layer_quant_config,
                "device": device,
                "skip_bias_add": float_module.skip_bias_add,
                "params_dtype": float_module.params_dtype,
                "quant_config": None,
                "prefix": float_module.prefix,
                "return_bias": float_module.return_bias,
                "disable_tp": float_module.disable_tp,
            }
            if hasattr(float_module, "v_head_size"):
                init_kwargs["v_head_size"] = float_module.v_head_size

            quant_layer = cls(**init_kwargs)
            if hasattr(float_module, "weight"):
                quant_layer.weight = float_module.weight
            if hasattr(float_module, "bias") and float_module.bias is not None:
                quant_layer.bias = float_module.bias
            if hasattr(float_module, "quant_method"):
                quant_layer.quant_method = float_module.quant_method

            quant_layer._init_quantizers()
            return quant_layer

    class QuantVLLMSharedFusedMoE(QuantVLLMFusedMoE):
        """Wrapper for vLLM SharedFusedMoE (same as FusedMoE with shared experts)."""

        def __init__(
            self,
            inner: vllm_shared_fused_moe.SharedFusedMoE,
            layer_quant_config: QLayerConfig,
            device: torch.device | None = None,
        ) -> None:
            super().__init__(inner=inner, layer_quant_config=layer_quant_config, device=device)

        @classmethod
        def from_float(
            cls,
            float_module: vllm_shared_fused_moe.SharedFusedMoE,
            layer_quant_config: QLayerConfig,
            device: torch.device | None = None,
            **kwargs: Any,
        ) -> "QuantVLLMSharedFusedMoE":
            if device is None:
                device = float_module.w13_weight.device if hasattr(float_module, "w13_weight") else torch.device("cuda")
            # Same as linear: use layer_quant_config from setup_config_per_layer (layer > type > global)
            return cls(
                inner=float_module,
                layer_quant_config=layer_quant_config,
                device=device,
            )

    def calibrate_moe_weight_params(model: torch.nn.Module) -> None:
        """Calibrate MoE _w13_weight_quantizer and _w2_weight_quantizer by running weights through quantizers.

        api.py _calibrate_all_params only processes QuantMixin._weight_quantizer/_bias_quantizer.
        MoE uses _w13_weight_quantizer/_w2_weight_quantizer and returns None for _weight_quantizer,
        so MoE weights are never calibrated. This helper runs w13/w2 through get_quant_weight and
        disables their observers, aligning with _do_calibration behavior.
        """
        for _name, module in model.named_modules():
            if not isinstance(module, QuantVLLMFusedMoE):
                continue
            if not hasattr(module, "_get_moe_quantizers"):
                continue
            module._init_moe_quantizers()
            _inp, _a2, w13_q, w2_q = module._get_moe_quantizers()
            w13 = getattr(module._inner, "w13_weight", None)
            w2 = getattr(module._inner, "w2_weight", None)
            for q, w in [(w13_q, w13), (w2_q, w2)]:
                if q is None or w is None:
                    continue
                if not isinstance(q, ScaledFakeQuantize):
                    continue
                is_not_calibrated = hasattr(q, "scale") and q.scale.numel() == 1 and q.scale.item() == 1
                if is_not_calibrated:
                    if w.device == torch.device("meta"):
                        continue
                    _ = module.get_quant_weight(w)
                q.disable_observer()

    def register_vllm_quantization_plugins() -> None:
        layer_map = {
            vllm_linear.RowParallelLinear: QuantVLLMRowParallelLinear,
            vllm_linear.ColumnParallelLinear: QuantVLLMColumnParallelLinear,
            vllm_linear.MergedColumnParallelLinear: QuantVLLMMergedColumnParallelLinear,
            vllm_linear.QKVParallelLinear: QuantVLLMQKVParallelLinear,
            vllm_fused_moe_layer.FusedMoE: QuantVLLMFusedMoE,
            vllm_shared_fused_moe.SharedFusedMoE: QuantVLLMSharedFusedMoE,
        }
        model_transformation.LAYER_TO_QUANT_LAYER_MAP.update(layer_map)
        _install_quark_moe_a2_patch()
        logger.info(f"vLLM quantization plugins registered successfully. Total layers registered: {len(layer_map)}")
else:

    def calibrate_moe_weight_params(model: torch.nn.Module) -> None:
        logger.warning("vLLM is not available. Cannot calibrate MoE weight parameters.")

    def register_vllm_quantization_plugins() -> None:
        logger.warning("vLLM is not available. Cannot register vLLM quantization plugins.")
