#
# Portions of this file are adapted from AMD Hyperloom:
# https://github.com/AMD-AGI/Hyperloom/blob/main/src/hyperloom/orchestrator/kernel/roofline_ceiling.py
#
# MIT License
#
# Copyright (c) 2026 Advanced Micro Devices, Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# Modifications copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Mem-bound decode roofline for mix-precision config pre-ranking.

Adapted from Hyperloom's ``src/hyperloom/orchestrator/kernel/roofline_ceiling.py``.
The Hyperloom formula (decode-only, memory-bound) is:

    peak_output_tok_per_sec
      = (HBM_BW_per_gpu * num_gpus)
        / (effective_weight_bytes / batch + kv_bytes_per_token * kv_seq_len)

We adapt it to mix-precision search: each ``QuantConfig`` from
``searcher.ConfigSearcher`` assigns a precision mode to each layer partition
(``self_attn`` / ``linear_attn`` / ``mlp`` / ``kv_cache`` / ``attention``).
The roofline divisor shrinks accordingly because per-element bytes drop for
quantized weights, so faster configs sort to the top of the perf rank.

Scope kept intentionally small:

* Memory-bound only (no compute ceiling, no two-sided ``min``) — the user
  asked for the "mem-bound roofline" pre-sort. We can add the compute side
  later if the rank turns out to be compute-dominated for any config.
* No SharedState / executor scaffolding. The Hyperloom executor logic
  was orchestration around a TraceLens trace; the math we want is
  ``compute_theoretical_peak_output_tok_per_sec``.
* Handles nested HF configs (Qwen3.5 multimodal puts text fields under
  ``text_config``) which the original helper didn't.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import torch.nn as nn

from .config import QuantConfig, normalize_quant_mode

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Hardware specs (mirrors HW_SPECS in Hyperloom roofline_ceiling.py).
# ---------------------------------------------------------------------------
HW_HBM_BW_GBPS: dict[str, float] = {
    "mi300x": 5300.0,
    "mi325x": 6000.0,
    "mi355x": 8000.0,
}


# ---------------------------------------------------------------------------
# Per-mode bytes per element. For weight IO under the mem-bound roofline.
# ``native`` is the model's runtime dtype (bf16 by default).
# ---------------------------------------------------------------------------
MODE_BYTES_PER_ELEM: dict[str, float] = {
    "native": 2.0,  # bf16
    "fp8": 1.0,
    "ptpc_fp8": 1.0,  # per-tensor-per-channel fp8 -> still 1 byte / elem
    "mxfp6_e2m3": 0.75,  # 6-bit mantissa+exp; ignore block-scale overhead
    "mxfp4_fp8": 0.5,  # weights mxfp4, activations fp8 -> weight IO is mxfp4
    "mxfp4": 0.5,
}


def _mode_bytes(mode: str | None, *, native_bytes: float = 2.0) -> float:
    """Bytes-per-element for a normalized mix-precision mode."""
    norm = normalize_quant_mode(mode) or "native"
    if norm == "native":
        return native_bytes
    return MODE_BYTES_PER_ELEM.get(norm, native_bytes)


# ---------------------------------------------------------------------------
# Model meta extraction (nested-config aware).
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelPerfMeta:
    """Just-enough fields for the per-partition mem-bound roofline.

    Each quantizable partition carries both its element count (``*_numel``)
    and its native byte budget (``*_bytes_native``). The native bytes reflect
    the *actual* on-checkpoint dtype per module (bf16, pre-quantized fp8,
    fp32, ...) — not an assumed bf16 — so ``native`` and excluded modules are
    sized correctly. Under a quant mode the partition's weight IO becomes
    ``min(numel * MODE_BYTES_PER_ELEM[mode], bytes_native)``: the ``min``
    guard prevents "quantizing" an already-smaller dtype into a larger one.

    Excluded modules (per ``exclude_patterns``) and non-Linear params
    (embeddings/norms/router) are folded into ``other_bytes_native`` and stay
    native regardless of config.
    """

    native_dtype_bytes: float  # representative native bytes (for KV cache fallback)
    num_layers: int
    hidden_size: int
    # KV cache geometry (per generated token, full-attention layers only).
    num_kv_heads: int
    head_dim: int
    full_attn_layers: int
    # Per-partition element counts (summed across all layers).
    self_attn_numel: int
    linear_attn_numel: int
    mlp_dense_numel: int
    moe_expert_numel: int
    # Per-partition native byte budgets (actual per-module dtype, summed).
    self_attn_bytes_native: int  # QKV+O projections (full_attn)
    linear_attn_bytes_native: int  # linear_attn layers (gated linear)
    mlp_dense_bytes_native: int  # always-active mlp/shared experts
    moe_expert_bytes_native: int  # routed-expert pool (full)
    other_bytes_native: int  # excluded modules + embeddings/norms/router/vision
    # MoE shape (0 for dense).
    num_experts: int
    experts_per_tok: int


def _unwrap_text_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Multimodal HF configs (Qwen3.5-VL, etc.) nest text fields under
    ``text_config``; the roofline math wants those flat. Prefer the
    nested block when present and merge top-level keys as fallback."""
    text = cfg.get("text_config")
    if isinstance(text, dict) and text.get("num_hidden_layers"):
        merged = dict(cfg)
        merged.update(text)
        return merged
    return cfg


def _resolve_native_dtype_bytes(cfg: dict[str, Any]) -> float:
    """Native runtime dtype bytes. Looks at quantization_config first
    (mirrors Hyperloom precedence) so pre-quantized FP8 checkpoints
    don't double-count."""
    quant_cfg = cfg.get("quantization_config")
    if isinstance(quant_cfg, dict):
        qm = str(quant_cfg.get("quant_method", "")).strip().lower()
        if qm in MODE_BYTES_PER_ELEM:
            return MODE_BYTES_PER_ELEM[qm]
    tag = cfg.get("torch_dtype") or cfg.get("dtype") or "bfloat16"
    tag = str(tag).strip().lower()
    if tag in {"float32", "fp32"}:
        return 4.0
    if tag in {"float16", "fp16", "bfloat16", "bf16"}:
        return 2.0
    if tag in MODE_BYTES_PER_ELEM:
        return MODE_BYTES_PER_ELEM[tag]
    return 2.0


def _kv_geometry_from_config(cfg: dict[str, Any]) -> dict[str, int]:
    """Extract KV-cache / MoE geometry scalars from a (flattened) HF config.

    These don't depend on ``exclude_patterns`` — they describe attention
    shape and expert routing, used by the KV term and the MoE
    activated-fraction. Shared with the model-based meta builder.
    """
    hidden = int(cfg.get("hidden_size") or 0)
    layers = int(cfg.get("num_hidden_layers") or 0)
    num_attn_heads = int(cfg.get("num_attention_heads") or 0)
    num_kv_heads = int(cfg.get("num_key_value_heads") or num_attn_heads or 0)
    head_dim = int(cfg.get("head_dim") or (hidden // num_attn_heads if num_attn_heads else 0))
    layer_types = cfg.get("layer_types")
    if isinstance(layer_types, list) and layer_types:
        full_attn = sum(1 for t in layer_types if t == "full_attention")
    else:
        full_attn = layers
    num_experts = int(cfg.get("num_experts") or cfg.get("n_routed_experts") or cfg.get("num_local_experts") or 0)
    experts_per_tok = int(cfg.get("num_experts_per_tok") or 0)
    return {
        "hidden": hidden,
        "layers": layers,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "full_attn_layers": full_attn,
        "num_experts": num_experts,
        "experts_per_tok": experts_per_tok,
    }


def load_model_perf_meta_from_model(
    model: Any,
    *,
    exclude_patterns: list[str] | None = None,
    model_type: str | None = None,
) -> ModelPerfMeta | None:
    """Build a ``ModelPerfMeta`` by walking a (meta-device) HF model.

    This is the precise path: it reads each ``nn.Linear``'s real ``numel``
    and per-module ``element_size()`` (so a pre-quantized fp8 checkpoint is
    counted at 1 byte/elem, bf16 at 2, fp32 at 4 — ``native`` is not assumed
    to be bf16), and it honours ``exclude_patterns`` at module granularity.

    Excluded modules (e.g. a subset of ``linear_attn`` projections, or the
    shared experts) fall into ``other_bytes_native`` and stay native. Any
    module a config would quantize is bucketed by partition so the scorer can
    shrink it. Non-Linear params (embeddings/norms/router) also land in
    ``other``.

    Returns ``None`` if the model has no ``config`` (can't derive KV geometry)
    or exposes no ``nn.Linear`` modules.
    """
    from .utils import categorize_layers

    cfg_obj = getattr(model, "config", None)
    if cfg_obj is None:
        return None
    raw = cfg_obj.to_dict() if hasattr(cfg_obj, "to_dict") else dict(getattr(cfg_obj, "__dict__", {}))
    cfg = _unwrap_text_config(raw)
    geo = _kv_geometry_from_config(cfg)

    # partition -> set(names), already stripped of excluded modules.
    categories = categorize_layers(model, model_type=model_type, exclude_patterns=exclude_patterns)
    name_to_partition: dict[str, str] = {}
    for part_name, layer_names in categories.items():
        for layer_name in layer_names:
            name_to_partition[layer_name] = part_name

    numel = {"self_attn": 0, "linear_attn": 0, "mlp_dense": 0, "moe_expert": 0}
    native = {"self_attn": 0, "linear_attn": 0, "mlp_dense": 0, "moe_expert": 0}
    other_bytes = 0
    total_linear_bytes = 0
    saw_linear = False

    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        saw_linear = True
        w = module.weight
        n = int(w.numel())
        elem = int(w.element_size())
        b = n * elem
        total_linear_bytes += b

        partition = name_to_partition.get(name)
        if partition is None:
            # Excluded module (or unclassified) -> always native.
            other_bytes += b
            continue
        if partition == "mlp":
            # Split routed experts (activated-fraction) from dense/shared mlp.
            low = name.lower()
            key = "moe_expert" if ("expert" in low and "shared" not in low) else "mlp_dense"
        elif partition in numel:
            key = partition
        else:
            other_bytes += b
            continue
        numel[key] += n
        native[key] += b

    if not saw_linear:
        return None

    # Non-Linear params (embeddings/norms/router) -> always native "other".
    non_linear_bytes = 0
    seen_linear_param_ids: set[int] = set()
    for _name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            seen_linear_param_ids.add(id(module.weight))
            if module.bias is not None:
                seen_linear_param_ids.add(id(module.bias))
                other_bytes += int(module.bias.numel() * module.bias.element_size())
    for _pname, param in model.named_parameters():
        if id(param) in seen_linear_param_ids:
            continue
        non_linear_bytes += int(param.numel() * param.element_size())
    other_bytes += non_linear_bytes

    # Representative native bytes for the KV-cache term (bf16 default).
    native_dtype_bytes = _resolve_native_dtype_bytes(cfg)

    return ModelPerfMeta(
        native_dtype_bytes=native_dtype_bytes,
        num_layers=int(geo["layers"]),
        hidden_size=int(geo["hidden"]),
        num_kv_heads=int(geo["num_kv_heads"]),
        head_dim=int(geo["head_dim"]),
        full_attn_layers=int(geo["full_attn_layers"]),
        self_attn_numel=numel["self_attn"],
        linear_attn_numel=numel["linear_attn"],
        mlp_dense_numel=numel["mlp_dense"],
        moe_expert_numel=numel["moe_expert"],
        self_attn_bytes_native=native["self_attn"],
        linear_attn_bytes_native=native["linear_attn"],
        mlp_dense_bytes_native=native["mlp_dense"],
        moe_expert_bytes_native=native["moe_expert"],
        other_bytes_native=other_bytes,
        num_experts=int(geo["num_experts"]),
        experts_per_tok=int(geo["experts_per_tok"]),
    )


# ---------------------------------------------------------------------------
# Mem-bound roofline applied to a mix-precision QuantConfig.
# ---------------------------------------------------------------------------
def _partition_bytes(mode: str | None, numel: int, native_bytes: int) -> int:
    """Weight IO for a partition under ``mode``.

    ``native`` keeps the on-checkpoint byte budget (per-module dtype, which
    may already be fp8/fp16/fp32). A quant mode uses
    ``numel * MODE_BYTES_PER_ELEM[mode]`` but is capped at ``native_bytes``
    via ``min`` — quantizing never makes a weight larger than it already is.
    """
    if normalize_quant_mode(mode) == "native" or numel <= 0:
        return native_bytes
    quant_elem = MODE_BYTES_PER_ELEM.get(normalize_quant_mode(mode))
    if quant_elem is None:
        return native_bytes
    return min(int(numel * quant_elem), native_bytes)


def compute_effective_weight_bytes(
    meta: ModelPerfMeta,
    config: QuantConfig,
    *,
    batch: int = 1,
) -> tuple[int, dict[str, int]]:
    """Per-decode-step weight IO under ``config``.

    Returns ``(effective_bytes, breakdown)`` where ``breakdown`` shows
    the bytes contributed by each partition. MoE expert union saturates
    with batch the same way Hyperloom models it:

        activated_fraction = min(1, batch * experts_per_tok / num_experts)
    """
    self_attn_mode = config.get("self_attn_mode", "native")
    linear_attn_mode = config.get("linear_attn_mode", "native")
    mlp_mode = config.get("mlp_mode", "native")
    # ``kv_cache_mode`` / ``attention_mode`` don't change weight bytes
    # — kv_cache shows up in the KV term, attention is activation-only.

    self_attn_b = _partition_bytes(self_attn_mode, meta.self_attn_numel, meta.self_attn_bytes_native)
    linear_attn_b = _partition_bytes(linear_attn_mode, meta.linear_attn_numel, meta.linear_attn_bytes_native)
    mlp_dense_b = _partition_bytes(mlp_mode, meta.mlp_dense_numel, meta.mlp_dense_bytes_native)

    # Routed experts: only ``activated_fraction`` of the pool gets read
    # per decode step at this batch.
    if meta.num_experts > 0 and meta.experts_per_tok > 0 and meta.moe_expert_bytes_native > 0:
        activated = min(1.0, batch * meta.experts_per_tok / meta.num_experts)
        moe_full = _partition_bytes(mlp_mode, meta.moe_expert_numel, meta.moe_expert_bytes_native)
        moe_b = int(moe_full * activated)
    else:
        moe_b = 0

    # "Other" (embeddings/router/norms/vision) is always-active, native.
    other_b = meta.other_bytes_native

    effective = self_attn_b + linear_attn_b + mlp_dense_b + moe_b + other_b
    return effective, {
        "self_attn": self_attn_b,
        "linear_attn": linear_attn_b,
        "mlp_dense": mlp_dense_b,
        "moe_expert": moe_b,
        "other": other_b,
    }


def compute_kv_bytes_per_token(
    meta: ModelPerfMeta,
    kv_cache_mode: str | None,
) -> int:
    """KV cache bytes per generated token across full_attn layers."""
    bytes_per_elem = _mode_bytes(kv_cache_mode, native_bytes=meta.native_dtype_bytes)
    return int(2 * meta.full_attn_layers * meta.num_kv_heads * meta.head_dim * bytes_per_elem)


@dataclass(frozen=True)
class PerfScore:
    config: QuantConfig
    peak_tok_per_sec: float
    effective_weight_bytes: int
    kv_bytes_per_token: int
    breakdown: dict[str, int]


def compute_perf_score(
    meta: ModelPerfMeta,
    config: QuantConfig,
    *,
    gpu_type: str,
    num_gpus: int = 1,
    batch: int = 1,
    isl: int = 1024,
    osl: int = 1024,
) -> PerfScore:
    """Decode-only mem-bound tok/sec ceiling for a single config.

    Same formula as Hyperloom's
    ``compute_theoretical_peak_output_tok_per_sec`` (memory side):

        bytes_per_token = effective_weight / batch + kv_bytes * kv_seq_len
        peak_tok_per_sec = (HBM_BW * num_gpus) / bytes_per_token
    """
    bw_gbps = HW_HBM_BW_GBPS.get((gpu_type or "").strip().lower(), 0.0)
    if bw_gbps <= 0:
        return PerfScore(config, 0.0, 0, 0, {})
    bw_total = bw_gbps * 1e9 * max(num_gpus, 1)

    eff_weight, breakdown = compute_effective_weight_bytes(meta, config, batch=batch)
    kv_bytes = compute_kv_bytes_per_token(meta, config.get("kv_cache_mode"))
    kv_seq_len = max(int(isl) + int(osl) // 2, 1)

    bytes_per_token = eff_weight / max(batch, 1) + kv_bytes * kv_seq_len
    if bytes_per_token <= 0:
        return PerfScore(config, 0.0, eff_weight, kv_bytes, breakdown)
    return PerfScore(
        config=config,
        peak_tok_per_sec=bw_total / bytes_per_token,
        effective_weight_bytes=eff_weight,
        kv_bytes_per_token=kv_bytes,
        breakdown=breakdown,
    )


def rank_configs_by_perf(
    meta: ModelPerfMeta,
    configs: list[QuantConfig],
    *,
    gpu_type: str,
    num_gpus: int = 1,
    batch: int = 1,
    isl: int = 1024,
    osl: int = 1024,
) -> list[PerfScore]:
    """Score and sort configs from fastest to slowest (descending tok/s)."""
    scored = [
        compute_perf_score(
            meta,
            c,
            gpu_type=gpu_type,
            num_gpus=num_gpus,
            batch=batch,
            isl=isl,
            osl=osl,
        )
        for c in configs
    ]
    scored.sort(key=lambda s: s.peak_tok_per_sec, reverse=True)
    return scored


def format_perf_rank_table(
    scored: list[PerfScore],
    *,
    limit: int = 50,
    partitions: list[str] | None = None,
) -> str:
    """Render a perf rank table (one config per row, fastest first)."""
    if not scored:
        return "(no configs to display)"
    if partitions is None:
        # Auto-detect partitions present in the first config.
        partition_order = ["linear_attn", "self_attn", "mlp", "kv_cache", "attention"]
        partitions = [p for p in partition_order if f"{p}_mode" in scored[0].config]

    headers = ["Rank", "Tok/s", "Weight(GiB)", "KV/tok(B)", *partitions]
    rows: list[list[str]] = []
    baseline_tps = scored[0].peak_tok_per_sec
    for i, s in enumerate(scored[:limit]):
        modes = [normalize_quant_mode(str(s.config.get(f"{p}_mode", "native"))) for p in partitions]
        speedup = (s.peak_tok_per_sec / baseline_tps) if baseline_tps else 0.0
        rows.append(
            [
                f"{i + 1}",
                f"{s.peak_tok_per_sec:>8.1f}({speedup:>4.2f}x)",
                f"{s.effective_weight_bytes / 2**30:.2f}",
                f"{s.kv_bytes_per_token:>5d}",
                *modes,
            ]
        )
    widths = [max(len(h), max((len(r[i]) for r in rows), default=0)) + 2 for i, h in enumerate(headers)]

    def fmt_row(cells: list[str]) -> str:
        return "".join(c.ljust(w) for c, w in zip(cells, widths, strict=True))

    sep = "-" * sum(widths)
    lines = [sep, fmt_row(headers), sep, *[fmt_row(r) for r in rows], sep]
    if len(scored) > limit:
        lines.append(f"... ({len(scored) - limit} more)")
    return "\n".join(lines)


__all__ = [
    "MODE_BYTES_PER_ELEM",
    "ModelPerfMeta",
    "PerfScore",
    "load_model_perf_meta_from_model",
    "compute_effective_weight_bytes",
    "compute_kv_bytes_per_token",
    "compute_perf_score",
    "rank_configs_by_perf",
    "format_perf_rank_table",
]
