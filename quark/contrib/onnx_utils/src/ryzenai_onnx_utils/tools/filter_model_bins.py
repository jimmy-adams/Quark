# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
Unified script to filter dyn_bins.zip for any hybrid LLM model.

Auto-detects whether the model uses eager or fused prefill by inspecting the
ONNX graph, then calls the appropriate filtering logic for each phase
(prefill + token) and produces a single merged txn_bins.zip.

Supports:
  - Full-fusion models (both prefill and token are DynamicDispatch)
  - TPS/eager models (prefill uses GQO/SSMLP/MatMulNBitsBf, token uses DynamicDispatch)

Usage:
    python filter_model_bins.py
        --model  path/to/model.onnx
        --bins   path/to/dyn_bins.zip
        [--output path/to/txn_bins.zip]
        [-v]
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import onnx

from . import filter_eager_bins, filter_fusion_bins

_logger = logging.getLogger(__name__)

EAGER_OP_TYPES = {
    "GQO",
    "SSMLP",
    "MatMulNBitsBf",
    "MLADFRMSNORM",
    "MLADFADD",
    "SILU",
    "ELWMUL",
    "MladfMatMul",
    "MladfMatMulBias",
}


def _get_if_branches(model: onnx.ModelProto):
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


def _classify_branch(graph: onnx.GraphProto) -> str:
    """Classify an ONNX subgraph as 'eager' or 'fused'.
    git
        'fused' = contains DynamicDispatch ops.
        'eager' = contains individual com.ryzenai ops (GQO, SSMLP, etc.).
    """
    has_dd = False
    has_eager = False
    for node in graph.node:
        if node.domain != "com.ryzenai":
            continue
        if node.op_type == "DynamicDispatch":
            has_dd = True
        elif node.op_type in EAGER_OP_TYPES:
            has_eager = True
    if has_dd:
        return "fused"
    if has_eager:
        return "eager"
    return "unknown"


def detect_model_type(model_path: Path) -> tuple[str, str, onnx.ModelProto]:
    """Detect model type by inspecting the ONNX graph.

    Returns (prefill_type, token_type, model) where each type is
    'eager', 'fused', or 'unknown'.
    """
    model = onnx.load(str(model_path), load_external_data=False)
    then_branch, else_branch = _get_if_branches(model)

    if then_branch is None and else_branch is None:
        ryzenai_ops = {n.op_type for n in model.graph.node if n.domain == "com.ryzenai"}
        if "DynamicDispatch" in ryzenai_ops:
            return "fused", "fused", model
        if ryzenai_ops & EAGER_OP_TYPES:
            return "eager", "eager", model
        return "unknown", "unknown", model

    prefill_type = _classify_branch(else_branch) if else_branch else "unknown"
    token_type = _classify_branch(then_branch) if then_branch else "unknown"

    return prefill_type, token_type, model


def _find_cache_dir(model_dir: Path) -> Path | None:
    """Locate the cache directory containing *_meta.json files."""
    for sub in ("cache", ".cache"):
        p = model_dir / sub
        if p.is_dir() and list(p.glob("*_meta.json")):
            return p
    if list(model_dir.glob("*_meta.json")):
        return model_dir
    return None


def _merge_zips(output_path: Path, *zip_paths: Path) -> int:
    """Merge multiple zip files into one, deduplicating by filename."""
    seen: set[str] = set()
    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zout:
        for src in zip_paths:
            if not src.exists():
                continue
            with zipfile.ZipFile(src, "r") as zin:
                for info in zin.infolist():
                    if info.is_dir() or info.filename in seen:
                        continue
                    seen.add(info.filename)
                    zout.writestr(info, zin.read(info.filename))
    return len(seen)


def run(
    model_path: Path,
    bins_path: Path,
    output_path: Path,
) -> None:
    if not model_path.exists():
        _logger.error("Model not found: %s", model_path)
        return
    model_dir = model_path.parent

    _logger.info("Loading model: %s", model_path)
    prefill_type, token_type, model = detect_model_type(model_path)

    print("\n" + "=" * 80)
    print("MODEL TYPE DETECTION")
    print("=" * 80)
    print(f"  Prefill: {prefill_type}")
    print(f"  Token:   {token_type}")
    print("=" * 80)

    cache_dir = _find_cache_dir(model_dir)
    then_branch, else_branch = _get_if_branches(model)

    temp_zips: list[Path] = []

    try:
        # -- Eager filtering (prefill and/or token) --
        use_flash_mha = filter_eager_bins._read_use_flash_mha(model_dir)
        _logger.info("FlashMHA: %s", "enabled" if use_flash_mha else "disabled")

        eager_graphs: list[tuple[onnx.GraphProto, str]] = []
        if prefill_type == "eager" and else_branch is not None:
            eager_graphs.append((else_branch, "eager/prefill"))
        if token_type == "eager" and then_branch is not None:
            eager_graphs.append((then_branch, "eager/token"))
        if prefill_type == "eager" and token_type == "eager" and then_branch is None and else_branch is None:
            eager_graphs.append((model.graph, "eager/flat"))

        if eager_graphs:
            _logger.info("Filtering eager-mode bins from %d graph(s)...", len(eager_graphs))
            all_eager_bins: dict[str, set[str]] = {}
            for graph, label in eager_graphs:
                result = filter_eager_bins.collect_dd_bins_from_graph(graph, label, use_flash_mha=use_flash_mha)
                if result:
                    for desc, keys in result.items():
                        all_eager_bins.setdefault(desc, set()).update(keys)

            if all_eager_bins:
                with tempfile.NamedTemporaryFile(suffix="_eager.zip", delete=False) as _f:
                    eager_zip = Path(_f.name)
                _logger.info(
                    "  DD get_all_txn_keys: %d groups, %d keys -> %s",
                    len(all_eager_bins),
                    sum(len(v) for v in all_eager_bins.values()),
                    eager_zip.name,
                )
                filter_eager_bins.filter_zip_with_dd_bins(bins_path, eager_zip, all_eager_bins)
                temp_zips.append(eager_zip)
            else:
                _logger.error(
                    "  DD get_all_txn_keys returned no keys for eager ops. "
                    "Check DD_PLUGINS_ROOT and ensure dyn_bins.zip is accessible."
                )

        # -- Fused bins filtering (from *_meta.json) --
        if cache_dir is not None:
            _logger.info("Filtering fused bins from *_meta.json in %s ...", cache_dir)
            key_infos = filter_fusion_bins.collect_keys_from_meta(cache_dir)
            if key_infos:
                with tempfile.NamedTemporaryFile(suffix="_meta.zip", delete=False) as _f:
                    meta_zip = Path(_f.name)
                temp_zips.append(meta_zip)
                total_keys = sum(len(ki.keys) for ki in key_infos)
                _logger.info(
                    "  %d key groups (%d exact keys) -> %s",
                    len(key_infos),
                    total_keys,
                    meta_zip.name,
                )
                filter_fusion_bins.filter_zip(bins_path, meta_zip, key_infos)
            else:
                _logger.warning("  No keys found in *_meta.json files")
        elif token_type == "fused":
            _logger.warning("Token phase is fused but no *_meta.json found in %s", model_dir)

        # -- Fused prefill (full-fusion model with no eager) --
        if prefill_type == "fused" and cache_dir is None:
            _logger.warning("Prefill is fused but no cache dir with *_meta.json found")

        # -- Merge --
        if not temp_zips:
            _logger.error("No bins were filtered -- nothing to output")
            return

        if len(temp_zips) == 1:
            shutil.copy2(temp_zips[0], output_path)
            total = 0
            with zipfile.ZipFile(output_path, "r") as z:
                total = sum(1 for i in z.infolist() if not i.is_dir())
            _logger.info("Output (single source): %s (%d entries)", output_path, total)
        else:
            total = _merge_zips(output_path, *temp_zips)
            _logger.info("Merged %d entries -> %s", total, output_path)

        in_size = bins_path.stat().st_size / (1024 * 1024)
        out_size = output_path.stat().st_size / (1024 * 1024)
        reduction = (1 - out_size / in_size) * 100 if in_size else 0

        print("\n" + "=" * 80)
        print("FINAL OUTPUT")
        print("=" * 80)
        print(f"  Input:  {bins_path}  ({in_size:.1f} MB)")
        print(f"  Output: {output_path}  ({out_size:.1f} MB)  ({reduction:.1f}% reduction)")
        print(f"  Total entries: {total}")
        print("=" * 80)

    finally:
        for tmp in temp_zips:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(
        description="Filter dyn_bins.zip for any hybrid LLM model (auto-detects eager vs fused prefill)",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Path to the ONNX model file (e.g. model.onnx)",
    )
    parser.add_argument("--bins", required=True, help="Path to dyn_bins.zip")
    parser.add_argument(
        "--output",
        default=None,
        help="Output filtered zip path (default: <model-dir>/.cache/txn_bins.zip)",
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

    if not filter_eager_bins._DD_AVAILABLE:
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

    model_dir = model_path.parent

    if args.output:
        output_path = Path(args.output)
    else:
        cache_dir = _find_cache_dir(model_dir)
        if cache_dir is None:
            cache_dir = model_dir / "cache"
            cache_dir.mkdir(exist_ok=True)
        output_path = cache_dir / "txn_bins.zip"

    if output_path.exists():
        _logger.warning("Output already exists, overwriting: %s", output_path)

    run(model_path, bins_path, output_path)
    _logger.info("Done.")


if __name__ == "__main__":
    main()
