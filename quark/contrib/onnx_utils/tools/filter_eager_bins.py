# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
Post-processing script to filter dyn_bins.zip for eager-mode prefill models.

Walks the ONNX graph directly (no *_meta.json dependency) to discover which
transaction binaries the model's com.ryzenai ops actually need, then produces
a smaller filtered zip using DD schema introspection.

Usage:
    python filter_eager_bins.py
        --model  path/to/model.onnx
        --bins   path/to/dyn_bins.zip
        [--output path/to/txn_bins.zip]
        [--branch eager|fused|both]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import zipfile
from collections import defaultdict
from pathlib import Path

import onnx

_logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# DD schema integration
# ---------------------------------------------------------------------------

try:
    import ryzenai_dynamic_dispatch as _dd

    _DD_AVAILABLE = True
except ImportError:
    _DD_AVAILABLE = False


def _dd_get_all_keys(op_name: str, **kwargs) -> list[str] | None:
    """Get all txn keys from DD across M values, filtered by fixed dimensions."""
    if not _DD_AVAILABLE or not hasattr(_dd, "llm_txn_query"):
        return None
    try:
        attrs = _dd.Attributes()
        for k, v in kwargs.items():
            if isinstance(v, bool | int | str | list):
                attrs.set(k, v)
        result = _dd.llm_txn_query.get_all_txn_keys(op_name, attrs)
        return list(result) if result else None
    except Exception as e:
        _logger.debug("DD get_all_txn_keys failed for %s: %s", op_name, e)
        return None


def _get_attr(node: onnx.NodeProto, name: str, default=None):
    for a in node.attribute:
        if a.name == name:
            if a.type == 1:
                return a.f
            if a.type == 2:
                return a.i
            if a.type == 3:
                return a.s.decode()
            if a.type == 7:
                return list(a.ints)
            if a.type == 6:
                return list(a.floats)
    return default


def _get_if_branches(
    model: onnx.ModelProto,
) -> tuple[onnx.GraphProto | None, onnx.GraphProto | None]:
    """Return (then_branch, else_branch) from the top-level If node."""
    for node in model.graph.node:
        if node.op_type == "If":
            then_g, else_g = None, None
            for attr in node.attribute:
                if attr.name == "then_branch":
                    then_g = attr.g
                elif attr.name == "else_branch":
                    else_g = attr.g
            return then_g, else_g
    return None, None


def _entry_key(name: str) -> str:
    """Normalize a zip entry name to a comparable key."""
    n = name.replace("\\", "/")
    for ext in (".bin", ".json"):
        if n.endswith(ext):
            n = n[: -len(ext)]
            break
    return n.replace("/", "_")


# ---------------------------------------------------------------------------
# FlashMHA config detection
# ---------------------------------------------------------------------------


def _read_use_flash_mha(model_dir: Path) -> bool:
    """Check if FlashMHA is enabled in genai_config.json session options."""
    config_path = model_dir / "genai_config.json"
    if not config_path.exists():
        return False
    try:
        config = json.loads(config_path.read_text())
        providers = config.get("model", {}).get("decoder", {}).get("session_options", {}).get("provider_options", [])
        for p in providers:
            opts = p.get("RyzenAI", {})
            if opts.get("hybrid_dbg_use_flash_mha") == "1":
                return True
    except Exception as e:
        _logger.debug("Failed to read genai_config.json: %s", e)
    return False


# ---------------------------------------------------------------------------
# DD-based per-node bin collection using get_all_txn_keys
# ---------------------------------------------------------------------------


def _collect_dd_bins_for_node(node: onnx.NodeProto, use_flash_mha: bool = False) -> dict[str, list[str]]:
    """Query DD's get_all_txn_keys for a single ONNX node, returning {desc: keys}."""
    result: dict[str, list[str]] = {}
    base_kw = {"op_version": "v2", "input_dtype": "bfloat16"}

    if node.op_type in ("MatMulNBitsBf", "MladfMatMul", "MladfMatMulBias"):
        K = _get_attr(node, "K")
        N = _get_attr(node, "N")
        grp = _get_attr(node, "block_size", _get_attr(node, "group_size", 128))
        if K is not None and N is not None:
            keys = _dd_get_all_keys("MladfMatMul", K=int(K), N=int(N), group_size=int(grp), **base_kw)
            if keys:
                result[f"MatMul K={K} N={N} grp={grp}"] = keys

    elif node.op_type == "GQO":
        o_K = _get_attr(node, "o_proj_K")
        o_N = _get_attr(node, "o_proj_N")
        o_grp = _get_attr(node, "o_proj_block_size", 128)
        nh = int(_get_attr(node, "num_heads", 1))
        kvh = int(_get_attr(node, "kv_num_heads", 1))
        hs = int(_get_attr(node, "head_size", 128))

        if o_K is not None and o_N is not None:
            keys = _dd_get_all_keys("MladfMatMul", K=int(o_K), N=int(o_N), group_size=int(o_grp), **base_kw)
            if keys:
                result[f"o_proj MatMul K={o_K} N={o_N}"] = keys

        if use_flash_mha:
            fmha_kw = {
                **base_kw,
                "wt_dtype": "bfloat16",
                "num_q_heads": nh,
                "num_kv_heads": kvh,
                "head_size": hs,
            }
            fmha_keys = _dd_get_all_keys("LlmFlashMha", **fmha_kw)
            if fmha_keys:
                result[f"FlashMHA nh={nh} kvh={kvh} hs={hs}"] = fmha_keys
        else:
            bmm_kw = {
                **base_kw,
                "wt_dtype": "bfloat16",
                "num_heads": nh,
                "num_kv_heads": kvh,
                "head_size": hs,
            }
            for dd_op, desc in [("Bmm1", "BMM1"), ("Bmm2", "BMM2")]:
                keys = _dd_get_all_keys(dd_op, **bmm_kw)
                if keys:
                    result[f"{desc} nh={nh} kvh={kvh} hs={hs}"] = keys

            softmax_keys = _dd_get_all_keys("MaskedSoftmax", **{**base_kw, "num_heads": nh, "head_size": hs})
            if softmax_keys:
                result[f"Softmax nh={nh} hs={hs}"] = softmax_keys

        rope_keys = _dd_get_all_keys(
            "MladfMhaRope",
            **{**base_kw, "head_size": hs, "transpose": "input"},
        )
        if rope_keys:
            nh_tag = f"_{nh}_"
            rope_keys = [k for k in rope_keys if nh_tag in k]
            if rope_keys:
                result[f"RoPE nh={nh} hs={hs}"] = rope_keys

    elif node.op_type == "SSMLP":
        for proj in ("gate", "up", "down"):
            K = _get_attr(node, f"{proj}_K")
            N = _get_attr(node, f"{proj}_N")
            grp = _get_attr(node, f"{proj}_block_size", 128)
            if K is not None and N is not None:
                keys = _dd_get_all_keys("MladfMatMul", K=int(K), N=int(N), group_size=int(grp), **base_kw)
                if keys:
                    result[f"{proj}_proj K={K} N={N}"] = keys

    elif node.op_type == "MLADFRMSNORM":
        keys = _dd_get_all_keys("MladfRmsNorm", **base_kw)
        if keys:
            result["RMSNORM"] = keys

    elif node.op_type == "MLADFADD":
        keys = _dd_get_all_keys("MladfAdd", **base_kw)
        if keys:
            result["ADD"] = keys

    elif node.op_type == "SILU":
        keys = _dd_get_all_keys("Silu", **base_kw)
        if keys:
            result["SILU"] = keys

    elif node.op_type == "ELWMUL":
        keys = _dd_get_all_keys("ElwMul", **base_kw)
        if keys:
            result["ELWMUL"] = keys

    return result


def collect_dd_bins_from_graph(
    graph: onnx.GraphProto, label: str, use_flash_mha: bool = False
) -> dict[str, set[str]] | None:
    """Walk graph nodes and collect txn bins from DD per node."""
    if not _DD_AVAILABLE or not hasattr(_dd, "llm_txn_query"):
        return None

    all_bins: dict[str, set[str]] = {}
    op_counts: dict[str, int] = defaultdict(int)

    _DD_SUPPORTED = {
        "MatMulNBitsBf",
        "GQO",
        "SSMLP",
        "MladfMatMul",
        "MladfMatMulBias",
        "MLADFRMSNORM",
        "MLADFADD",
        "SILU",
        "ELWMUL",
    }

    for node in graph.node:
        if node.domain != "com.ryzenai":
            continue
        if node.op_type not in _DD_SUPPORTED:
            continue
        op_counts[node.op_type] += 1
        node_bins = _collect_dd_bins_for_node(node, use_flash_mha=use_flash_mha)
        for desc, keys in node_bins.items():
            all_bins.setdefault(desc, set()).update(keys)

    if not all_bins:
        return None

    _logger.info("[%s] DD bins collected for ops: %s", label, dict(op_counts))
    for desc, keys in sorted(all_bins.items()):
        _logger.info("[%s]   %s: %d bins", label, desc, len(keys))
    return all_bins


def filter_zip_with_dd_bins(
    dyn_bins_path: Path,
    output_path: Path,
    dd_bins: dict[str, set[str]],
) -> None:
    """Filter dyn_bins.zip using exact key sets from DD's get_all_txn_keys.

    DD's C++ layer returns auxiliary bins (_param, _ctrl, _ctrl_meta)
    directly, so no Python-side suffix stripping is needed.
    """
    all_dd_keys: set[str] = set()
    for keys in dd_bins.values():
        all_dd_keys.update(keys)

    kept = 0
    total = 0
    matched_per_desc: dict[str, list[str]] = defaultdict(list)

    with zipfile.ZipFile(dyn_bins_path, "r") as zin:
        total = sum(1 for i in zin.infolist() if not i.is_dir())
        with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zout:
            for info in zin.infolist():
                if info.is_dir():
                    continue
                key = _entry_key(info.filename)
                if key in all_dd_keys:
                    zout.writestr(info, zin.read(info.filename))
                    kept += 1
                    for desc, op_keys in dd_bins.items():
                        if key in op_keys:
                            matched_per_desc[desc].append(key)
                            break

    print("\n" + "=" * 80)
    print("TRANSACTION BINARY REPORT  (DD get_all_txn_keys)")
    print("=" * 80)

    for desc in sorted(matched_per_desc.keys()):
        keys_list = sorted(set(matched_per_desc[desc]))
        print(f"\n--- {desc} ({len(keys_list)} bins) ---")
        for k in keys_list:
            print(f"    {k}")

    print(f"\nTotal bins kept: {kept} / {total} ({(1 - kept / total) * 100:.1f}% reduction)" if total else "")
    print("=" * 80)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Filter dyn_bins.zip for eager-mode models")
    parser.add_argument("--model", required=True, help="Path to the ONNX model (e.g. fusion.onnx)")
    parser.add_argument("--bins", required=True, help="Path to dyn_bins.zip")
    parser.add_argument(
        "--output",
        default=None,
        help="Output filtered zip path (default: <model-dir>/cache/txn_bins.zip)",
    )
    parser.add_argument(
        "--branch",
        choices=["else", "then", "both", "flat"],
        default="else",
        help="Which If-node branch to scan for eager ops: "
        "else (else_branch), then (then_branch), both, "
        "or flat (no If node, scan entire graph)",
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

    model_path = Path(args.model)
    bins_path = Path(args.bins)

    if not model_path.exists():
        _logger.error("Model not found: %s", model_path)
        return
    if not bins_path.exists():
        _logger.error("dyn_bins.zip not found: %s", bins_path)
        return

    if args.output:
        output_path = Path(args.output)
    else:
        model_dir = model_path.parent
        cache_dir = None
        for sub in ("cache", ".cache"):
            p = model_dir / sub
            if p.is_dir():
                cache_dir = p
                break
        if cache_dir is None:
            cache_dir = model_dir / "cache"
            cache_dir.mkdir(exist_ok=True)
        output_path = cache_dir / "txn_bins.zip"
    if output_path.exists():
        _logger.warning("Output already exists, overwriting: %s", output_path)

    _logger.info("Loading model: %s", model_path)
    model = onnx.load(str(model_path), load_external_data=False)

    # --- Determine which graph(s) to scan ---
    graphs: list[tuple[onnx.GraphProto, str]] = []
    if args.branch == "flat":
        _logger.info("Scanning entire graph (no If node)")
        graphs.append((model.graph, "flat"))
    else:
        then_branch, else_branch = _get_if_branches(model)
        if then_branch is None and else_branch is None:
            _logger.warning("No If node found in model, falling back to flat scan")
            graphs.append((model.graph, "flat"))
        else:
            if args.branch in ("else", "both") and else_branch is not None:
                graphs.append((else_branch, "else_branch"))
            if args.branch in ("then", "both") and then_branch is not None:
                graphs.append((then_branch, "then_branch"))

    # --- Check if FlashMHA is enabled in genai_config.json ---
    use_flash_mha = _read_use_flash_mha(model_path.parent)
    _logger.info(
        "FlashMHA: %s (from genai_config.json)",
        "enabled" if use_flash_mha else "disabled",
    )

    # --- Collect bins using DD get_all_txn_keys ---
    dd_bins: dict[str, set[str]] | None = None
    for graph, label in graphs:
        result = collect_dd_bins_from_graph(graph, label, use_flash_mha=use_flash_mha)
        if result:
            if dd_bins is None:
                dd_bins = result
            else:
                for desc, keys in result.items():
                    dd_bins.setdefault(desc, set()).update(keys)

    if not dd_bins:
        _logger.error(
            "DD get_all_txn_keys returned no bins. Check DD_PLUGINS_ROOT and ensure dyn_bins.zip is accessible."
        )
        raise SystemExit(1)

    _logger.info(
        "Using DD get_all_txn_keys (%d groups, %d total keys)",
        len(dd_bins),
        sum(len(v) for v in dd_bins.values()),
    )
    filter_zip_with_dd_bins(bins_path, output_path, dd_bins)
    _logger.info("Done. Output: %s", output_path)


if __name__ == "__main__":
    main()
