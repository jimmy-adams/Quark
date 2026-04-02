# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
Standalone script to filter dyn_bins.zip using *_meta.json files.

Reads the DynamicDispatch *_meta.json files from a model's cache directory,
computes exact transaction binary keys from op metadata (shapes, attrs)
using DD schema introspection, and produces a filtered zip containing only
the required binaries.

Usage:
    python filter_fusion_bins.py
        --model-dir  path/to/model_directory
        --bins       path/to/dyn_bins.zip
        [--output    path/to/txn_bins.zip]
        [--cache-dir path/to/.cache]   (auto-detected if omitted)
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import zipfile
from collections import defaultdict
from pathlib import Path

_logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# DD schema integration — required for key generation.
# ---------------------------------------------------------------------------

try:
    import ryzenai_dynamic_dispatch as _dd

    _DD_AVAILABLE = True
except ImportError:
    _DD_AVAILABLE = False


def _dd_set_attrs(attrs, kwargs: dict):
    """Populate a DD Attributes object from keyword arguments."""
    for k, v in kwargs.items():
        if isinstance(v, bool | int | str | list):
            attrs.set(k, v)


def _dd_get_keys(op_name: str, shapes: list[int], **kwargs) -> list[str] | None:
    """Get txn keys from DD's OpSchemaRegistry. Returns None if unavailable."""
    if not _DD_AVAILABLE:
        return None
    try:
        attrs = _dd.Attributes()
        _dd_set_attrs(attrs, kwargs)
        result = _dd.llm_txn_query.get_txn_keys(op_name, shapes, attrs)
        return list(result) if result else None
    except Exception as e:
        _logger.debug("DD get_txn_keys failed for %s: %s", op_name, e)
        return None


def _dd_get_all_keys(op_name: str, **kwargs) -> list[str] | None:
    """Get all txn keys from DD across M values, filtered by fixed dimensions.

    Unlike _dd_get_keys which requires exact shapes (M, K, N), this returns keys
    across all M values for the given fixed-dimension configuration.
    Returns None if DD or get_all_txn_keys is unavailable.
    """
    if not _DD_AVAILABLE or not hasattr(_dd, "llm_txn_query"):
        return None
    try:
        attrs = _dd.Attributes()
        _dd_set_attrs(attrs, kwargs)
        result = _dd.llm_txn_query.get_all_txn_keys(op_name, attrs)
        return list(result) if result else None
    except Exception as e:
        _logger.debug("DD get_all_txn_keys failed for %s: %s", op_name, e)
        return None


# ---------------------------------------------------------------------------
# meta.json parsing
# ---------------------------------------------------------------------------


def _load_meta_json(path: Path) -> dict | None:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        _logger.warning("Failed to load %s: %s", path, e)
        return None


def _meta_json_to_parts(meta: dict):
    op_list = []
    for op in meta.get("op_list", []):
        op_list.append(
            {
                "type": op.get("type", ""),
                "attrs": op.get("attrs", {}),
                "in_args": list(op.get("in_args", [])),
                "out_args": list(op.get("out_args", [])),
                "const_args": list(op.get("const_args", [])),
            }
        )
    tensor_map = {}
    for name, info in meta.get("tensor_map", {}).items():
        shape = info.get("shape", [])
        tensor_map[name] = {
            "shape": [int(x) for x in shape] if shape else [],
            "dynamic_shapes": list(info.get("dynamic_shapes", [])) or [],
        }
    dynamic_shape_list = meta.get("dynamic_shape_list", [])
    return op_list, tensor_map, dynamic_shape_list


def _get_shape(tensor_map: dict, name: str, dynamic_shape_list: list[dict] | None = None) -> list[list[int]] | None:
    if not name or name not in tensor_map:
        return None
    info = tensor_map[name]
    shape = info.get("shape")
    if not shape:
        return None
    dyn_shapes = info.get("dynamic_shapes")
    if dyn_shapes and dynamic_shape_list:
        shapes_out = []
        for shape_cfg in dynamic_shape_list:
            resolved = []
            for i, dim in enumerate(shape):
                if i < len(dyn_shapes) and isinstance(dyn_shapes[i], str) and dyn_shapes[i] in shape_cfg:
                    resolved.append(int(shape_cfg[dyn_shapes[i]]))
                else:
                    resolved.append(int(dim))
            shapes_out.append(resolved)
        return shapes_out
    return [[int(d) for d in shape]] if shape else None


# ---------------------------------------------------------------------------
# KeyInfo -- per-op reporting structure
# ---------------------------------------------------------------------------


class KeyInfo:
    def __init__(self, op_type: str, description: str, keys: set[str]):
        self.op_type = op_type
        self.description = description
        self.keys = keys
        self.matched: list[str] = []


# ---------------------------------------------------------------------------
# Key generation -- uses DD schema introspection exclusively
# ---------------------------------------------------------------------------


def _op_to_key_infos(
    op: dict,
    tensor_map: dict,
    dynamic_shape_list: list[dict] | None = None,
) -> list[KeyInfo]:
    """Compute required transaction keys for an op via DD schema introspection."""
    keys: set[str] = set()
    op_type = op.get("type", "")
    attrs = op.get("attrs", {})
    infos: list[KeyInfo] = []

    def _get_attr(name: str, default=None):
        a = attrs.get(name)
        if a is None:
            return default
        if isinstance(a, dict) and "value" in a:
            v = a["value"]
            if isinstance(v, list) and len(v) == 1:
                return v[0]
            return v
        return a

    def _resolve_shapes(tensor_name: str):
        shapes = _get_shape(tensor_map, tensor_name, dynamic_shape_list)
        return shapes if shapes else []

    def _get_shape_from_attr(attr_name: str) -> list[int] | None:
        val = attrs.get(attr_name)
        if val is not None:
            if isinstance(val, dict) and "value" in val:
                val = val["value"]
            if isinstance(val, list):
                return [int(x) for x in val]
        return None

    def _flag(name: str) -> bool:
        v = _get_attr(name)
        if v is None:
            return False
        if isinstance(v, bool):
            return v
        try:
            return bool(int(v))
        except (ValueError, TypeError):
            return str(v).lower() in ("1", "true", "yes")

    # ---- per-op key builders (DD schema introspection only) ----

    def _add_mladfmatmulbias(
        M: int,
        K: int,
        N: int,
        grp: int,
        op_version: str = "v2",
        ctrl_pkt: bool = False,
        preempt: bool = False,
        lora: bool = False,
    ):
        dd_kw = {
            "op_version": op_version,
            "enable_ctrl_pkt": ctrl_pkt,
            "enable_preemption": preempt,
            "enable_lora": lora,
            "input_dtype": "bfloat16",
            "b_dtype": "uint4",
            "group_size": grp,
        }

        dd_keys = _dd_get_keys("MladfMatMul", [M, K], wt_shape=[K, N], wt_dtype="uint4", **dd_kw)
        if dd_keys is not None:
            keys.update(dd_keys)
            return
        dd_bins = _dd_get_all_keys("MladfMatMul", K=K, N=N, **dd_kw)
        if dd_bins is not None:
            keys.update(dd_bins)

    def _add_mladfmatmulbias_gm(
        M: int,
        K: int,
        N: int,
        grp: int,
        op_version: str,
        gm_suffix: str,
        ctrl_pkt: bool = False,
    ):
        """Add GM-variant keys by appending the gm suffix to standard keys.

        The DD runtime uses separate TXN entries for global-memory mode,
        constructed as ``<standard_key><gm_suffix>`` where gm_suffix is
        ``_{head_num}_{total_seq_len}_gm``.  When ctrl packets are enabled
        the runtime also fetches ``<key><gm_suffix>_ctrl`` and
        ``<key><gm_suffix>_ctrl_meta``.

        ``enable_ctrl_pkt`` must be forwarded to DD because the flat+ctrl
        variant uses a different txn directory prefix (``prmptflat``).
        """
        dd_kw = {
            "op_version": op_version,
            "enable_ctrl_pkt": ctrl_pkt,
            "enable_preemption": False,
            "enable_lora": False,
            "input_dtype": "bfloat16",
            "b_dtype": "uint4",
            "group_size": grp,
        }
        dd_keys = _dd_get_keys("MladfMatMul", [M, K], wt_shape=[K, N], wt_dtype="uint4", **dd_kw)
        if dd_keys is not None:
            for k in dd_keys:
                if k.endswith(("_param", "_ctrl", "_ctrl_meta")):
                    continue
                gm_key = k + gm_suffix
                keys.add(gm_key)
                if ctrl_pkt:
                    keys.add(gm_key + "_ctrl")
                    keys.add(gm_key + "_ctrl_meta")

    def _add_mladfrmsnorm(
        M: int,
        K: int,
        op_version: str = "v2",
        ctrl_pkt: bool = False,
        preempt: bool = False,
    ):
        dd_kw = {
            "op_version": op_version,
            "enable_ctrl_pkt": ctrl_pkt,
            "enable_preemption": preempt,
            "input_dtype": "bfloat16",
        }
        dd_keys = _dd_get_keys("MladfRmsNorm", [M, K], **dd_kw)
        if dd_keys is not None:
            keys.update(dd_keys)
            return
        dd_bins = _dd_get_all_keys("MladfRmsNorm", K=K, **dd_kw)
        if dd_bins is not None:
            keys.update(dd_bins)

    def _add_silu(
        M: int,
        K: int,
        op_version: str = "v2",
        ctrl_pkt: bool = False,
        preempt: bool = False,
    ):
        dd_kw = {
            "op_version": op_version,
            "enable_ctrl_pkt": ctrl_pkt,
            "enable_preemption": preempt,
            "input_dtype": "bfloat16",
        }
        dd_keys = _dd_get_keys("Silu", [M, K], **dd_kw)
        if dd_keys is not None:
            keys.update(dd_keys)
            return
        dd_bins = _dd_get_all_keys("Silu", K=K, **dd_kw)
        if dd_bins is not None:
            keys.update(dd_bins)

    def _add_elwmul(
        M: int,
        K: int,
        op_version: str = "v2",
        ctrl_pkt: bool = False,
        preempt: bool = False,
    ):
        dd_kw = {
            "op_version": op_version,
            "enable_ctrl_pkt": ctrl_pkt,
            "enable_preemption": preempt,
            "input_dtype": "bfloat16",
        }
        dd_keys = _dd_get_keys("ElwMul", [M, K], **dd_kw)
        if dd_keys is not None:
            keys.update(dd_keys)
            return
        dd_bins = _dd_get_all_keys("ElwMul", K=K, **dd_kw)
        if dd_bins is not None:
            keys.update(dd_bins)

    def _add_mladfadd(
        M: int,
        K: int,
        op_version: str = "v2",
        ctrl_pkt: bool = False,
        preempt: bool = False,
    ):
        dd_kw = {
            "op_version": op_version,
            "enable_ctrl_pkt": ctrl_pkt,
            "enable_preemption": preempt,
            "input_dtype": "bfloat16",
        }
        dd_keys = _dd_get_keys("MladfAdd", [M, K], **dd_kw)
        if dd_keys is not None:
            keys.update(dd_keys)
            return
        dd_bins = _dd_get_all_keys("MladfAdd", K=K, **dd_kw)
        if dd_bins is not None:
            keys.update(dd_bins)

    def _add_mladfmharope(
        B: int,
        M: int,
        head_size: int,
        K: int,
        op_version: str = "v2",
        model: str = "LLAMA2",
        transpose: str = "none",
        use_gm: bool = False,
        total_seq_len: int = 0,
        preempt: bool = False,
    ):
        wt_K_dim = K * 2
        dd_kw = {
            "op_version": op_version,
            "enable_preemption": preempt,
            "model_name": model,
            "transpose": transpose,
            "use_gm": use_gm,
            "total_seq_len": total_seq_len,
            "input_dtype": "bfloat16",
        }
        dd_keys = _dd_get_keys(
            "MladfMhaRope",
            [B, M, head_size],
            wt_shape=[1, 1, wt_K_dim],
            wt_dtype="bfloat16",
            **dd_kw,
        )
        if dd_keys is not None:
            keys.update(dd_keys)
            return
        dd_bins = _dd_get_all_keys("MladfMhaRope", head_size=head_size, **dd_kw)
        if dd_bins is not None:
            keys.update(dd_bins)

    def _add_flat_mlp(M: int, K: int, N: int, sv_k: int = 128, gelu: bool = False):
        dd_kw = {
            "input_dtype": "bfloat16",
            "weight_dtype": "int4",
            "output_dtype": "bfloat16",
            "group_size": sv_k,
            "enable_gelu_activation": gelu,
            "enable_ctrl_pkt": True,
        }
        dd_bins = _dd_get_all_keys("FlatMlp", K=K, N=N, **dd_kw)
        if dd_bins is not None:
            keys.update(dd_bins)

    def _add_flat_mha(
        q_num_heads: int,
        kv_num_heads: int,
        seq_len_q: int,
        seq_len_total_k: int,
        head_size: int,
        total_seq_len: int = 0,
        rope_dim: int = 0,
        ctrl_pkt: bool = True,
        lora: bool = False,
        sliding: bool = False,
    ):
        dd_kw = {
            "input_dtype": "bfloat16",
            "output_dtype": "bfloat16",
            "q_num_heads": q_num_heads,
            "kv_num_heads": kv_num_heads,
            "head_size": head_size,
            "enable_ctrl_pkt": ctrl_pkt,
            "enable_lora": lora,
            "sliding_window": sliding,
        }
        dd_bins = _dd_get_all_keys("FlatMha", **dd_kw)
        if dd_bins is not None:
            keys.update(dd_bins)

    def _add_flatmhattft(
        N_q: int,
        N_kv: int,
        S_q: int,
        S_k: int,
        head_size: int,
        use_gm: bool = True,
        total_seq_len: int = 0,
        all_sq_values: set[int] | None = None,
    ):
        dd_kw = {
            "input_dtype": "bfloat16",
            "weight_dtype": "bfloat16",
            "output_dtype": "bfloat16",
            "num_q_heads": N_q,
            "num_kv_heads": N_kv,
        }
        all_dd_keys = _dd_get_all_keys("FlatMhaTtft", **dd_kw)
        if all_dd_keys is not None:
            if all_sq_values:
                # FLATMHATTFT prefill: S_q = S_k = sequence_length_padded.
                # Filter to only bins matching the model's dynamic configs.
                for key in all_dd_keys:
                    base = key
                    for aux in ("_ctrl_meta", "_ctrl"):
                        if base.endswith(aux):
                            base = base[: -len(aux)]
                            break
                    # Check if this bin's S_q matches a known value.
                    # Key format: {prefix}_{N_q}_{N_kv}_{S_q}_{S_k}_{hs}[_{tsl}_gm]
                    matched = False
                    for sq in all_sq_values:
                        sq_str = f"_{N_q}_{N_kv}_{sq}_{sq}_{head_size}"
                        if sq_str in base:
                            matched = True
                            break
                    if matched:
                        keys.add(key)
                _logger.info(
                    "  FLATMHATTFT: kept %d / %d DD keys (filtered by %d S_q values)",
                    len([k for k in keys if "flat_mha_a16bfw16bfacc16bf" in k]),
                    len(all_dd_keys),
                    len(all_sq_values),
                )
            else:
                keys.update(all_dd_keys)

    def _add_flat_rms_add(a_shape: list[int], b_shape: list[int], ctrl_pkt: bool = False):
        eps_version = ""
        if _get_attr("eps_version") == "eps6":
            eps_version = "eps6"
        dd_kw = {
            "input_dtype": "bfloat16",
            "weight_dtype": "bfloat16",
            "output_dtype": "bfloat16",
            "enable_ctrl_pkt": ctrl_pkt,
            "eps_version": eps_version,
        }
        all_dd_keys = _dd_get_all_keys("FlatRmsAdd", **dd_kw)
        if all_dd_keys is not None:
            # FlatRMSAdd key contains the K dimension from a_shape/b_shape.
            # Filter to only keep bins matching this model's K value.
            K_a = a_shape[-1] if a_shape else None
            if K_a is not None:
                for key in all_dd_keys:
                    base = key
                    for aux in ("_ctrl_meta", "_ctrl"):
                        if base.endswith(aux):
                            base = base[: -len(aux)]
                            break
                    if f"_{K_a}__" in base:
                        keys.add(key)
                _logger.info(
                    "  FlatRMSAdd: kept %d / %d DD keys (K=%s)",
                    len([k for k in keys if "flat_rms_add" in k]),
                    len(all_dd_keys),
                    K_a,
                )
            else:
                keys.update(all_dd_keys)

    def _add_bmm(
        B0: int,
        M0: int,
        K0: int,
        B1: int,
        K1: int,
        N1: int,
        op_version: str = "v2",
        preempt: bool = False,
        transpose: bool = False,
    ):
        bmm_op = "Bmm1" if transpose else "Bmm2"
        dd_kw = {
            "op_version": op_version,
            "enable_preemption": preempt,
            "input_dtype": "bfloat16",
            "wt_dtype": "bfloat16",
        }
        dd_keys = _dd_get_keys(bmm_op, [B0, M0, K0], wt_shape=[B1, K1, N1], **dd_kw)
        if dd_keys is not None:
            keys.update(dd_keys)
            return
        dd_bins = _dd_get_all_keys(
            bmm_op,
            num_heads=B0,
            num_kv_heads=B1,
            head_size=K0 if transpose else N1,
            **dd_kw,
        )
        if dd_bins is not None:
            keys.update(dd_bins)

    def _add_maskedsoftmax(
        B: int,
        M: int,
        K: int,
        headsize: int,
        op_version: str = "v2",
        preempt: bool = False,
    ):
        dd_kw = {
            "op_version": op_version,
            "enable_preemption": preempt,
            "head_size": headsize,
            "input_dtype": "bfloat16",
        }
        dd_keys = _dd_get_keys("MaskedSoftmax", [B, M, K], **dd_kw)
        if dd_keys is not None:
            keys.update(dd_keys)
            return
        dd_bins = _dd_get_all_keys("MaskedSoftmax", num_heads=B, **dd_kw)
        if dd_bins is not None:
            keys.update(dd_bins)

    # ---- Resolve shapes for symbolic dim attrs ----

    def _resolve_symbolic_shape(raw_shape: list, max_dims: int) -> list[list[int]]:
        """Resolve a raw attr shape list that may contain symbolic dim names."""
        shape_list: list[list[int]] = []
        if not isinstance(raw_shape, list) or len(raw_shape) < max_dims:
            return shape_list
        has_symbolic = any(isinstance(x, str) and not x.isdigit() for x in raw_shape[:max_dims])
        if has_symbolic and dynamic_shape_list:
            for shape_cfg in dynamic_shape_list:
                resolved = []
                for x in raw_shape[:max_dims]:
                    if isinstance(x, int | float) or isinstance(x, str) and x.isdigit():
                        resolved.append(int(x))
                    elif isinstance(x, str) and x in shape_cfg:
                        resolved.append(int(shape_cfg[x]))
                    else:
                        break
                if len(resolved) >= max_dims:
                    shape_list.append(resolved)
        else:
            resolved = []
            for x in raw_shape[:max_dims]:
                if isinstance(x, int | float) or isinstance(x, str) and x.isdigit():
                    resolved.append(int(x))
                elif isinstance(x, str) and dynamic_shape_list:
                    for cfg in dynamic_shape_list:
                        if x in cfg:
                            resolved.append(int(cfg[x]))
                            break
                    else:
                        break
                else:
                    break
            if len(resolved) >= max_dims:
                shape_list.append(resolved)
        return shape_list

    # ================================================================
    # Op-type dispatch
    # ================================================================

    if op_type in ("MladfMatMul", "MladfMatMulBias"):
        in_args = op.get("in_args", [])
        out_args = op.get("out_args", [])
        const_args = op.get("const_args", [])
        ov = str(_get_attr("op_version", "v2"))
        ctrl = _flag("enable_ctrl_pkt")
        preempt = _flag("preemption")
        lora_flag = _flag("lora")
        grp = 128
        grp_attr = _get_attr("group_size")
        if grp_attr is not None:
            with contextlib.suppress(ValueError, TypeError):
                grp = int(grp_attr)

        # GM (global-memory) attributes — needed for GM-variant bins.
        use_gm = _flag("use_gm") or _get_attr("external_buffers") is not None
        head_num = 0
        total_seq_len = 0
        if use_gm:
            with contextlib.suppress(ValueError, TypeError):
                head_num = int(_get_attr("head_num", 0))
            with contextlib.suppress(ValueError, TypeError):
                total_seq_len = int(_get_attr("total_seq_len", 0))
        gm_mode = use_gm and total_seq_len > 0
        gm_suffix = ""
        if gm_mode:
            gm_suffix = f"_{head_num}_{total_seq_len}_gm" if head_num else f"_{total_seq_len}_gm"

        x_name = in_args[0] if in_args else None
        y_name = out_args[0] if out_args else None
        w_name = const_args[0] if const_args else None

        def _emit_matmul(M: int, K: int, N: int):
            _add_mladfmatmulbias(M, K, N, grp, ov, ctrl_pkt=ctrl, preempt=preempt, lora=lora_flag)
            if ov != "v2" or ctrl or preempt:
                _add_mladfmatmulbias(M, K, N, grp, "v2", ctrl_pkt=False, preempt=False, lora=False)
            if gm_mode:
                _add_mladfmatmulbias_gm(M, K, N, grp, ov, gm_suffix, ctrl_pkt=ctrl)

        # Resolve N from weight tensor (constant across dynamic shapes).
        N = None
        K = None
        if w_name and w_name in tensor_map:
            wsh = tensor_map[w_name].get("shape")
            if wsh and len(wsh) >= 2:
                K = int(wsh[0])
                N = int(wsh[1])

        # Collect all (M, K) pairs from resolved input shapes.
        mk_pairs: list[tuple[int, int]] = []
        for shapes in _resolve_shapes(x_name or ""):
            if shapes and len(shapes) >= 3:
                mk_pairs.append((int(shapes[-2]), int(shapes[-1])))

        if mk_pairs:
            if K is None:
                K = mk_pairs[0][1]
            if N is None:
                y_shapes = _resolve_shapes(y_name or "")
                N = K
                if y_shapes and y_shapes[0] and len(y_shapes[0]) >= 2:
                    N = int(y_shapes[0][-1])
            for M_i, K_i in mk_pairs:
                _emit_matmul(M_i, K_i, N)
            M = mk_pairs[0][0]
        elif K is not None and N is not None:
            # Fallback: no input shape resolved, use weight shape and output.
            M = 1
            for shapes in _resolve_shapes(y_name or ""):
                if shapes and len(shapes) >= 2:
                    M = int(shapes[-2])
                    break
            _emit_matmul(M, K, N)
        else:
            M = None

        gm_desc = f"|gm(h={head_num},s={total_seq_len})" if gm_mode else ""
        flags_desc = (
            f"{ov}{'|ctrl' if ctrl else ''}{'|preempt' if preempt else ''}{'|lora' if lora_flag else ''}{gm_desc}"
        )
        desc = f"MatMul {flags_desc} M={M} K={K} N={N} grp={grp}" if M else f"MatMul {flags_desc} (unresolved)"
        infos.append(KeyInfo(op_type, desc, set(keys)))

    elif op_type == "MLADFRMSNORM":
        in_args = op.get("in_args", [])
        name = in_args[0] if in_args else None
        ov = str(_get_attr("op_version", "v2"))
        ctrl = _flag("enable_ctrl_pkt")
        preempt = _flag("preemption")
        for shapes in _resolve_shapes(name or ""):
            if shapes and len(shapes) >= 2:
                M, K = int(shapes[-2]), int(shapes[-1])
                _add_mladfrmsnorm(M, K, ov, ctrl_pkt=ctrl, preempt=preempt)
                if ov != "v2" or ctrl or preempt:
                    _add_mladfrmsnorm(M, K, "v2", ctrl_pkt=False, preempt=False)
        flags_desc = f"{ov}{'|ctrl' if ctrl else ''}{'|preempt' if preempt else ''}"
        infos.append(KeyInfo(op_type, f"MLADFRMSNORM {flags_desc} {len(keys)} keys", set(keys)))

    elif op_type == "SILU":
        in_args = op.get("in_args", [])
        name = in_args[0] if in_args else None
        ov = str(_get_attr("op_version", "v2"))
        ctrl = _flag("enable_ctrl_pkt")
        preempt = _flag("preemption")
        for shapes in _resolve_shapes(name or ""):
            if shapes and len(shapes) >= 2:
                M, K = int(shapes[-2]), int(shapes[-1])
                _add_silu(M, K, ov, ctrl_pkt=ctrl, preempt=preempt)
        flags_desc = f"{ov}{'|ctrl' if ctrl else ''}{'|preempt' if preempt else ''}"
        infos.append(KeyInfo(op_type, f"SILU {flags_desc} {len(keys)} keys", set(keys)))

    elif op_type == "ELWMUL":
        in_args = op.get("in_args", [])
        name = in_args[0] if in_args else None
        ov = str(_get_attr("op_version", "v2"))
        ctrl = _flag("enable_ctrl_pkt")
        preempt = _flag("preemption")
        shape_set: set[tuple[int, int]] = set()
        for shapes in _resolve_shapes(name or ""):
            if not shapes:
                continue
            if len(shapes) == 2:
                shape_set.add((int(shapes[0]), int(shapes[1])))
            elif len(shapes) >= 3:
                shape_set.add((int(shapes[-2]), int(shapes[-1])))
        if not shape_set:
            _logger.warning("  ELWMUL: shape resolution failed, using fallback (1, 128)")
            shape_set = {(1, 128)}
        for M, K in shape_set:
            _add_elwmul(M, K, ov, ctrl_pkt=ctrl, preempt=preempt)
        flags_desc = f"{ov}{'|ctrl' if ctrl else ''}{'|preempt' if preempt else ''}"
        infos.append(KeyInfo(op_type, f"ELWMUL {flags_desc} {len(keys)} keys", set(keys)))

    elif op_type == "MLADFADD":
        in_args = op.get("in_args", [])
        name = in_args[0] if in_args else None
        ov = str(_get_attr("op_version", "v2"))
        ctrl = _flag("enable_ctrl_pkt")
        preempt = _flag("preemption")
        shape_set: set[tuple[int, int]] = set()
        for shapes in _resolve_shapes(name or ""):
            if not shapes:
                continue
            if len(shapes) == 2:
                shape_set.add((int(shapes[0]), int(shapes[1])))
            elif len(shapes) >= 3:
                shape_set.add((int(shapes[-2]), int(shapes[-1])))
        if not shape_set:
            _logger.warning("  MLADFADD: shape resolution failed, using fallback (1, 128)")
            shape_set = {(1, 128)}
        for M, K in shape_set:
            _add_mladfadd(M, K, ov, ctrl_pkt=ctrl, preempt=preempt)
        flags_desc = f"{ov}{'|ctrl' if ctrl else ''}{'|preempt' if preempt else ''}"
        infos.append(KeyInfo(op_type, f"MLADFADD {flags_desc} {len(keys)} keys", set(keys)))

    elif op_type == "MLADFMHAROPE":
        in_args = op.get("in_args", [])
        act_name = in_args[0] if len(in_args) > 0 else None
        wts_name = in_args[1] if len(in_args) > 1 else None
        ov = str(_get_attr("op_version", "v2"))
        preempt = _flag("preemption")
        model = _get_attr("model_name") or "LLAMA2"
        transpose = _get_attr("transpose") or "none"
        use_gm = bool(_get_attr("use_gm") or _get_attr("external_buffers"))
        total_seq_len = 0
        if use_gm:
            tsl = _get_attr("total_seq_len")
            if tsl is not None:
                with contextlib.suppress(ValueError, TypeError):
                    total_seq_len = int(tsl)
        shape_set_rope: set[tuple[int, int, int, int]] = set()
        act_list = _resolve_shapes(act_name or "") or []
        wts_list = _resolve_shapes(wts_name or "") or []
        for act_shapes, wts_shapes in zip(act_list, wts_list, strict=False) if len(act_list) == len(wts_list) else []:
            if not act_shapes or not wts_shapes:
                continue
            offset = 1 if len(act_shapes) == 4 else 0
            if len(act_shapes) < offset + 3 or len(wts_shapes) < 3:
                continue
            B = int(act_shapes[offset + 0])
            M = int(act_shapes[offset + 1])
            head_size = int(act_shapes[offset + 2])
            K = int(wts_shapes[2]) // 2
            shape_set_rope.add((B, M, head_size, K))
        if not shape_set_rope and act_list and wts_list:
            act_shapes, wts_shapes = act_list[0], wts_list[0]
            if act_shapes and wts_shapes and len(act_shapes) >= 3 and len(wts_shapes) >= 3:
                offset = 1 if len(act_shapes) == 4 else 0
                shape_set_rope.add(
                    (
                        int(act_shapes[offset]),
                        int(act_shapes[offset + 1]),
                        int(act_shapes[offset + 2]),
                        int(wts_shapes[2]) // 2,
                    )
                )
        if not shape_set_rope:
            _logger.warning("  MLADFMHAROPE: shape resolution failed, using fallback (1, 1, 128, 128)")
            shape_set_rope = {(1, 1, 128, 128)}
        for B, M, head_size, K in shape_set_rope:
            _add_mladfmharope(
                B,
                M,
                head_size,
                K,
                ov,
                model,
                transpose,
                use_gm,
                total_seq_len or M,
                preempt=preempt,
            )
        flags_desc = f"{ov}{'|preempt' if preempt else ''}"
        desc = f"MLADFMHAROPE {flags_desc} model={model} transpose={transpose}"
        infos.append(KeyInfo(op_type, f"{desc} {len(keys)} keys", set(keys)))

    elif op_type == "FlatMLP":
        input_shape = _get_shape_from_attr("input_shape")
        sv_k = 128
        grp = _get_attr("group_size")
        if grp is not None:
            with contextlib.suppress(ValueError, TypeError):
                sv_k = int(grp)
        gelu = bool(_get_attr("enable_gelu_activation"))
        shape_set_mlp: set[tuple[int, int, int]] = set()
        if input_shape is not None and len(input_shape) >= 3:
            shape_set_mlp.add((int(input_shape[0]), int(input_shape[1]), int(input_shape[2])))
        else:
            in_args = op.get("in_args", [])
            out_args = op.get("out_args", [])
            const_args = op.get("const_args", [])
            in_name = in_args[0] if in_args else None
            out_name = out_args[0] if out_args else None
            w_name = const_args[0] if const_args else None
            in_list = _resolve_shapes(in_name or "") or []
            out_list = _resolve_shapes(out_name or "") or []
            for in_sh, out_sh in zip(in_list, out_list, strict=False) if len(in_list) == len(out_list) else []:
                if not in_sh or len(in_sh) < 2:
                    continue
                M, K = int(in_sh[-2]), int(in_sh[-1])
                N = K
                if out_sh and len(out_sh) >= 2:
                    N = int(out_sh[-1])
                elif w_name and w_name in tensor_map:
                    wsh = tensor_map[w_name].get("shape")
                    if wsh and len(wsh) >= 2:
                        N = int(wsh[1])
                        if N % 2 == 0:
                            N = N // 2
                shape_set_mlp.add((M, K, N))
            if not shape_set_mlp and in_list:
                in_sh = in_list[0]
                if in_sh and len(in_sh) >= 2:
                    M, K = int(in_sh[-2]), int(in_sh[-1])
                    shape_set_mlp.add((M, K, K))
        if not shape_set_mlp:
            _logger.warning("  FlatMLP: shape resolution failed, using fallback (1, 3072, 11008)")
            shape_set_mlp = {(1, 3072, 11008)}
        for M, K, N in shape_set_mlp:
            _add_flat_mlp(M, K, N, sv_k, gelu)
            _add_silu(M, N, "v2")
            _add_elwmul(M, N, "v2")
        infos.append(KeyInfo(op_type, f"FlatMLP sv_k={sv_k} gelu={gelu} {len(keys)} keys", set(keys)))

    elif op_type == "FlatRMSAdd":
        a_shape = _get_shape_from_attr("a_shape")
        b_shape = _get_shape_from_attr("b_shape")
        if a_shape is not None and b_shape is not None:
            shape_pairs = [(a_shape, b_shape)]
        else:
            in_args = op.get("in_args", [])
            a_name = in_args[0] if len(in_args) > 0 else None
            b_name = in_args[1] if len(in_args) > 1 else None
            shapes_a_list = _resolve_shapes(a_name or "") or []
            shapes_b_list = _resolve_shapes(b_name or "") or []
            shape_pairs = []
            for sa, sb in zip(shapes_a_list, shapes_b_list, strict=False):
                if sa and sb:
                    shape_pairs.append(([int(d) for d in sa], [int(d) for d in sb]))
            if not shape_pairs and shapes_a_list and shapes_b_list:
                shape_pairs = [
                    (
                        [int(d) for d in shapes_a_list[0]],
                        [int(d) for d in shapes_b_list[0]],
                    )
                ]
        ctrl = _flag("enable_ctrl_pkt")
        for a_sh, b_sh in shape_pairs:
            _add_flat_rms_add(a_sh, b_sh, ctrl_pkt=ctrl)
            if a_sh:
                M_add = a_sh[-2] if len(a_sh) >= 2 else 1
                K_add = a_sh[-1]
                _add_mladfadd(M_add, K_add, "v2")
                _add_mladfrmsnorm(M_add, K_add, "v2")
        flags_desc = f"{'ctrl' if ctrl else 'base'}"
        infos.append(KeyInfo(op_type, f"FlatRMSAdd {flags_desc} {len(keys)} keys", set(keys)))

    elif op_type == "FLATMHA":
        raw_shape = attrs.get("input_shape")
        if isinstance(raw_shape, dict) and "value" in raw_shape:
            raw_shape = raw_shape["value"]
        shape_list: list[list[int]] = []
        if isinstance(raw_shape, list) and len(raw_shape) >= 5:
            shape_list = _resolve_symbolic_shape(raw_shape, min(len(raw_shape), 7))
        enable_ctrl_pkt = _get_attr("enable_ctrl_pkt") is not False
        lora = bool(_get_attr("lora_enabled") or _get_attr("enable_lora"))
        sliding = bool(_get_attr("sliding_window") or _get_attr("sliding_window_enabled"))
        rotary_embedding_dim = _get_attr("rotary_embedding_dim")
        rope_dim = int(rotary_embedding_dim) if rotary_embedding_dim is not None else 0
        shape_set_mha: set[tuple[int, int, int, int, int, int, int]] = set()
        for input_shape in shape_list:
            rp = int(input_shape[6]) if len(input_shape) >= 7 else rope_dim
            if len(input_shape) == 5:
                kv_nh, q_nh, seq_q, seq_k, hs = (
                    int(input_shape[0]),
                    int(input_shape[1]),
                    int(input_shape[2]),
                    int(input_shape[3]),
                    int(input_shape[4]),
                )
                shape_set_mha.add((q_nh, kv_nh, seq_q, seq_k, hs, 0, rp))
            elif len(input_shape) >= 6:
                kv_nh, q_nh, seq_q = (
                    int(input_shape[0]),
                    int(input_shape[1]),
                    int(input_shape[2]),
                )
                tsl = int(input_shape[3])
                hs = int(input_shape[4])
                seq_k = int(input_shape[5])
                shape_set_mha.add((q_nh, kv_nh, seq_q, seq_k, hs, tsl, rp))
        if not shape_set_mha:
            _logger.warning("  FLATMHA: shape resolution failed, using fallback (32, 32, 1, 4096, 128, 0, 0)")
            shape_set_mha = {(32, 32, 1, 4096, 128, 0, 0)}

        # Build expected key suffixes from the model's dynamic_shape_list.
        # FLATMHA key format: {prefix}_{q_nh}_{kv_nh}_{seq_q}_{total_k}_{hs}_{seq_k}[_{rope}]
        # We filter DD's full key set to only include the total_k/seq_k values
        # that this model actually declares, avoiding over-fetching.
        expected_suffixes: set[str] = set()
        for q_nh, kv_nh, seq_q, seq_k, hs, tsl, rp in shape_set_mha:
            if tsl > 0:
                suffix = f"_{q_nh}_{kv_nh}_{seq_q}_{tsl}_{hs}_{seq_k}"
            else:
                suffix = f"_{q_nh}_{kv_nh}_{seq_q}_{seq_k}_{hs}"
            if rp > 0 and rp != hs:
                suffix += f"_{rp}"
            expected_suffixes.add(suffix)

        first = next(iter(shape_set_mha))
        dd_kw = {
            "input_dtype": "bfloat16",
            "output_dtype": "bfloat16",
            "q_num_heads": first[0],
            "kv_num_heads": first[1],
            "head_size": first[4],
            "enable_ctrl_pkt": enable_ctrl_pkt,
            "enable_lora": lora,
            "sliding_window": sliding,
        }
        all_dd_keys = _dd_get_all_keys("FlatMha", **dd_kw)

        if all_dd_keys:
            for key in all_dd_keys:
                base = key
                for aux in ("_ctrl_meta", "_ctrl"):
                    if base.endswith(aux):
                        base = base[: -len(aux)]
                        break
                if any(base.endswith(s) for s in expected_suffixes):
                    keys.add(key)
            _logger.info(
                "  FLATMHA: kept %d / %d DD keys (filtered by %d dynamic configs)",
                len(keys),
                len(all_dd_keys),
                len(expected_suffixes),
            )

        for q_nh, kv_nh, seq_q, seq_k, hs, _tsl, _rp in shape_set_mha:
            _add_bmm(q_nh, seq_q, seq_k, kv_nh, seq_k, hs, "v2")
            _add_bmm(q_nh, seq_q, hs, kv_nh, hs, seq_k, "v2", transpose=True)
            _add_maskedsoftmax(q_nh, seq_q, seq_k, hs, "v2")
        desc = f"FLATMHA lora={lora} sliding={sliding}"
        infos.append(KeyInfo(op_type, f"{desc} {len(keys)} keys", set(keys)))

    elif op_type == "FLATMHATTFT":
        raw_shape = attrs.get("input_shape")
        if isinstance(raw_shape, dict) and "value" in raw_shape:
            raw_shape = raw_shape["value"]
        shape_list_ttft: list[list[int]] = []
        if isinstance(raw_shape, list) and len(raw_shape) >= 5:
            shape_list_ttft = _resolve_symbolic_shape(raw_shape, 5)
        use_gm = _get_attr("disable_gm") is not True
        total_seq_len = 0
        if use_gm:
            tsl = _get_attr("total_seq_len")
            if tsl is not None:
                with contextlib.suppress(ValueError, TypeError):
                    total_seq_len = int(tsl)
        shape_set_ttft: set[tuple[int, int, int, int, int]] = set()
        for input_shape in shape_list_ttft:
            shape_set_ttft.add(
                (
                    int(input_shape[0]),
                    int(input_shape[1]),
                    int(input_shape[2]),
                    int(input_shape[3]),
                    int(input_shape[4]),
                )
            )
        if not shape_set_ttft:
            _logger.warning("  FLATMHATTFT: shape resolution failed, using fallback (32, 32, 128, 128, 128)")
            shape_set_ttft = {(32, 32, 128, 128, 128)}
        all_sq_values = {S_q for _, _, S_q, _, _ in shape_set_ttft}
        for N_q, N_kv, S_q, S_k, H in shape_set_ttft:
            _add_flatmhattft(
                N_q,
                N_kv,
                S_q,
                S_k,
                H,
                use_gm,
                total_seq_len,
                all_sq_values=all_sq_values,
            )
            break  # call once — all S_q values passed via all_sq_values
        infos.append(KeyInfo(op_type, f"FLATMHATTFT use_gm={use_gm} {len(keys)} keys", set(keys)))

    elif op_type == "BMM":
        ov = str(_get_attr("op_version", "v2"))
        preempt = _flag("preemption")
        in_args = op.get("in_args", [])
        lhs = in_args[0] if len(in_args) > 0 else None
        rhs = in_args[1] if len(in_args) > 1 else None
        for lsh in _resolve_shapes(lhs or ""):
            if lsh and len(lsh) >= 3:
                B0, M0, K0 = int(lsh[0]), int(lsh[1]), int(lsh[2])
                for rsh in _resolve_shapes(rhs or ""):
                    if rsh and len(rsh) >= 3:
                        B1, K1, N1 = int(rsh[0]), int(rsh[1]), int(rsh[2])
                        _add_bmm(B0, M0, K0, B1, K1, N1, ov, preempt=preempt)
        flags_desc = f"{ov}{'|preempt' if preempt else ''}"
        infos.append(KeyInfo(op_type, f"BMM {flags_desc} {len(keys)} keys", set(keys)))

    elif op_type == "MaskedSoftmax":
        ov = str(_get_attr("op_version", "v2"))
        preempt = _flag("preemption")
        headsize = 128
        hs_attr = _get_attr("head_size", 128)
        with contextlib.suppress(ValueError, TypeError):
            headsize = int(hs_attr)
        in_args = op.get("in_args", [])
        name = in_args[0] if in_args else None
        for shapes in _resolve_shapes(name or ""):
            if shapes and len(shapes) >= 4:
                B, M, K = int(shapes[0]), int(shapes[1]), int(shapes[2])
                _add_maskedsoftmax(B, M, K, headsize, ov, preempt=preempt)
        flags_desc = f"{ov}{'|preempt' if preempt else ''}"
        infos.append(
            KeyInfo(
                op_type,
                f"MaskedSoftmax {flags_desc} H={headsize} {len(keys)} keys",
                set(keys),
            )
        )

    else:
        _logger.debug("Unknown op type %s, skipping", op_type)

    return infos


# ---------------------------------------------------------------------------
# Collect all KeyInfos from all *_meta.json files
# ---------------------------------------------------------------------------


def collect_keys_from_meta(cache_dir: Path) -> list[KeyInfo]:
    meta_files = sorted(cache_dir.glob("*_meta.json"))
    if not meta_files:
        _logger.error("No *_meta.json files found in %s", cache_dir)
        return []

    _logger.info("Found %d meta.json file(s) in %s", len(meta_files), cache_dir)
    all_infos: list[KeyInfo] = []

    for meta_path in meta_files:
        meta = _load_meta_json(meta_path)
        if meta is None:
            continue
        _logger.info("  Processing: %s", meta_path.name)
        op_list, tensor_map, dynamic_shape_list = _meta_json_to_parts(meta)
        op_counts: dict[str, int] = defaultdict(int)

        for op in op_list:
            op_type = op.get("type", "")
            try:
                key_infos = _op_to_key_infos(op, tensor_map, dynamic_shape_list)
            except Exception as e:
                _logger.warning("  [%s] Failed to compute keys: %s", op_type, e)
                continue
            if key_infos:
                op_counts[op_type] += 1
                all_infos.extend(key_infos)

        _logger.info("    Op types processed: %s", dict(op_counts))

    return all_infos


# ---------------------------------------------------------------------------
# Filter zip using exact keys from DD
# ---------------------------------------------------------------------------


def _entry_key(name: str) -> str:
    n = name.replace("\\", "/")
    for ext in (".bin", ".json"):
        if n.endswith(ext):
            n = n[: -len(ext)]
            break
    return n.replace("/", "_")


def filter_zip(
    dyn_bins_path: Path,
    output_path: Path,
    key_infos: list[KeyInfo],
) -> None:
    all_required: set[str] = set()
    for ki in key_infos:
        all_required.update(ki.keys)

    print("\n--- Key collection summary ---")
    print(f"  Exact keys: {len(all_required)}")
    _logger.info("Exact keys: %d", len(all_required))

    kept = 0
    total = 0
    with zipfile.ZipFile(dyn_bins_path, "r") as zin:
        total = sum(1 for i in zin.infolist() if not i.is_dir())
        with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zout:
            for info in zin.infolist():
                if info.is_dir():
                    continue
                key = _entry_key(info.filename)

                if key in all_required:
                    zout.writestr(info, zin.read(info.filename))
                    kept += 1
                    for ki in key_infos:
                        if key in ki.keys:
                            ki.matched.append(key)
                            break

    # Report
    print("\n" + "=" * 80)
    print("TRANSACTION BINARY REPORT  (meta.json-based, DD schema)")
    print("=" * 80)

    op_groups: dict[str, list[KeyInfo]] = defaultdict(list)
    for ki in key_infos:
        op_groups[ki.op_type].append(ki)

    for op_type, ki_list in op_groups.items():
        all_matched = sorted({k for ki in ki_list for k in ki.matched})
        all_keys_requested = sorted({k for ki in ki_list for k in ki.keys})
        print(f"\n--- {op_type} ({len(all_matched)} bins matched, {len(all_keys_requested)} exact keys requested) ---")

        sub: dict[str, list[str]] = defaultdict(list)
        for ki in ki_list:
            if ki.matched:
                for k in sorted(set(ki.matched)):
                    sub[ki.description].append(k)
            elif ki.description not in sub:
                sub[ki.description] = []

        for desc, keys_list in sub.items():
            unique = sorted(set(keys_list))
            print(f"  {desc}: {len(unique)} bins")
            for k in unique[:20]:
                print(f"    {k}")
            if len(unique) > 20:
                print(f"    ... and {len(unique) - 20} more")

        if all_keys_requested:
            unmatched = set(all_keys_requested) - {k for ki in ki_list for k in ki.matched}
            if unmatched:
                print(f"  ** {len(unmatched)} UNMATCHED exact keys (not in zip):")
                for k in sorted(unmatched)[:10]:
                    print(f"    MISS: {k}")
                if len(unmatched) > 10:
                    print(f"    ... and {len(unmatched) - 10} more")

    in_size = dyn_bins_path.stat().st_size / (1024 * 1024)
    out_size = output_path.stat().st_size / (1024 * 1024)
    reduction = (1 - out_size / in_size) * 100 if in_size else 0
    print(f"\nTotal bins kept: {kept} / {total}")
    print(f"Input:  {dyn_bins_path}  ({in_size:.1f} MB)")
    print(f"Output: {output_path}  ({out_size:.1f} MB)  ({reduction:.1f}% reduction)")
    print("=" * 80)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Filter dyn_bins.zip using *_meta.json files from the model cache",
    )
    parser.add_argument(
        "--model-dir",
        required=True,
        help="Path to the model directory (containing .cache/ or cache/)",
    )
    parser.add_argument("--bins", required=True, help="Path to dyn_bins.zip")
    parser.add_argument(
        "--output",
        default=None,
        help="Output filtered zip path (default: <model-dir>/cache/txn_bins.zip)",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Explicit cache dir with *_meta.json (auto-detected from model-dir if omitted)",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument(
        "--plugins-root",
        default=None,
        help="Path to directory containing dyn_bins.zip for DD plugin loading. "
        "Sets DD_PLUGINS_ROOT env var. Defaults to parent of --bins.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    if not _DD_AVAILABLE:
        _logger.error("ryzenai_dynamic_dispatch is not installed. DD schema introspection is required for filtering.")
        raise SystemExit(1)

    if args.plugins_root:
        os.environ["DD_PLUGINS_ROOT"] = args.plugins_root
    elif "DD_PLUGINS_ROOT" not in os.environ and args.bins:
        os.environ["DD_PLUGINS_ROOT"] = str(Path(args.bins).parent)

    model_dir = Path(args.model_dir)
    bins_path = Path(args.bins)

    if not model_dir.is_dir():
        _logger.error("Model directory not found: %s", model_dir)
        return
    if not bins_path.exists():
        _logger.error("dyn_bins.zip not found: %s", bins_path)
        return

    if args.cache_dir:
        cache_dir = Path(args.cache_dir)
    else:
        cache_dir = None
        for sub in ("cache", ".cache"):
            p = model_dir / sub
            if p.is_dir() and list(p.glob("*_meta.json")):
                cache_dir = p
                break
        if cache_dir is None:
            if list(model_dir.glob("*_meta.json")):
                cache_dir = model_dir
            else:
                _logger.error(
                    "No *_meta.json files found in %s/.cache or %s/cache. Use --cache-dir to specify.",
                    model_dir,
                    model_dir,
                )
                return

    if args.output:
        output_path = Path(args.output)
    else:
        output_cache = None
        for sub in ("cache", ".cache"):
            p = model_dir / sub
            if p.is_dir():
                output_cache = p
                break
        if output_cache is None:
            output_cache = model_dir / "cache"
            output_cache.mkdir(exist_ok=True)
        output_path = output_cache / "txn_bins.zip"
    if output_path.exists():
        _logger.warning("Output already exists, overwriting: %s", output_path)

    _logger.info("Cache dir: %s", cache_dir)
    _logger.info("dyn_bins:  %s", bins_path)

    key_infos = collect_keys_from_meta(cache_dir)
    if not key_infos:
        _logger.error("No transaction keys found -- nothing to filter")
        return

    total_keys = sum(len(ki.keys) for ki in key_infos)
    _logger.info("Collected %d key groups (%d exact keys)", len(key_infos), total_keys)

    filter_zip(bins_path, output_path, key_infos)
    _logger.info("Done. Output: %s", output_path)


if __name__ == "__main__":
    main()
