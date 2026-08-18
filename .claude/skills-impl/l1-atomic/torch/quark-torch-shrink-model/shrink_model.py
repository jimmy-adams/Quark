#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""
Shrink a HuggingFace safetensors model to 1 hidden layer for debugging.

Reads model.safetensors.index.json to identify which shards contain which
layers, then rewrites only the needed shards without loading the full model.

Standalone script — no quark installation required.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

_SKILL_DIR = Path(__file__).resolve().parent
if str(_SKILL_DIR) not in sys.path:
    sys.path.insert(0, str(_SKILL_DIR))

try:
    from safetensors import safe_open
    from safetensors.torch import save_file
except ImportError as exc:
    raise ImportError("safetensors is required: pip install safetensors") from exc

# Matches layer index in weight keys across common architectures:
#   model.layers.N.            — LLaMA / Qwen / Mistral / Gemma
#   layers.N.  (no prefix)     — DeepSeek-V4
#   transformer.h.N.           — GPT-2 / Falcon
#   model.blocks.N.            — MPT
#   model.transformer.layer.N. — BERT-style
_LAYER_INDEX_PATTERNS = [
    re.compile(r"^(?P<prefix>.*?\.)layers\.(?P<index>\d+)\.(?P<suffix>.*)$"),
    re.compile(r"^(?P<prefix>)layers\.(?P<index>\d+)\.(?P<suffix>.*)$"),
    re.compile(r"^(?P<prefix>.*?\.)h\.(?P<index>\d+)\.(?P<suffix>.*)$"),
    re.compile(r"^(?P<prefix>.*?\.)blocks\.(?P<index>\d+)\.(?P<suffix>.*)$"),
    re.compile(r"^(?P<prefix>.*?\.)transformer\.layer\.(?P<index>\d+)\.(?P<suffix>.*)$"),
]

# config.json keys that store the total number of hidden layers
_LAYER_COUNT_CONFIG_KEYS = [
    "num_hidden_layers",  # LLaMA / Qwen / Mistral / Gemma
    "n_layer",  # GPT-2 / Falcon
    "num_layers",  # GPT-NeoX
    "n_layers",
]


def _extract_layer_index(weight_key: str) -> int | None:
    for pattern in _LAYER_INDEX_PATTERNS:
        match = pattern.match(weight_key)
        if match:
            return int(match.group("index"))
    return None


def _detect_all_layer_indices(weight_map: dict[str, str]) -> list[int]:
    layer_indices: set[int] = set()
    for weight_key in weight_map:
        layer_index = _extract_layer_index(weight_key)
        if layer_index is not None:
            layer_indices.add(layer_index)
    if not layer_indices:
        raise ValueError(
            "Could not detect any layer indices in weight_map. "
            "The model may use an unsupported weight key naming convention."
        )
    return sorted(layer_indices)


def _remap_weight_key(weight_key: str, old_index_to_new_index: dict[int, int]) -> str:
    for pattern in _LAYER_INDEX_PATTERNS:
        match = pattern.match(weight_key)
        if match:
            old_index = int(match.group("index"))
            new_index = old_index_to_new_index.get(old_index, old_index)
            return weight_key[: match.start("index")] + str(new_index) + weight_key[match.end("index") :]
    return weight_key


def _should_keep_weight(weight_key: str, kept_layer_indices: set[int]) -> bool:
    layer_index = _extract_layer_index(weight_key)
    if layer_index is None:
        return True
    return layer_index in kept_layer_indices


def _process_shard(
    source_shard_path: Path,
    destination_shard_path: Path,
    kept_layer_indices: set[int],
    old_index_to_new_index: dict[int, int],
    all_keys_in_shard: list[str],
) -> dict[str, str]:
    kept_keys = [key for key in all_keys_in_shard if _should_keep_weight(key, kept_layer_indices)]
    tensors: dict[str, object] = {}
    shard_metadata: dict[str, str] = {}

    with safe_open(str(source_shard_path), framework="pt", device="cpu") as shard_file:
        raw_metadata = shard_file.metadata()
        if raw_metadata:
            shard_metadata = dict(raw_metadata)
        for weight_key in kept_keys:
            new_key = _remap_weight_key(weight_key, old_index_to_new_index)
            tensors[new_key] = shard_file.get_tensor(weight_key)

    save_file(tensors, str(destination_shard_path), metadata=shard_metadata or None)
    return {_remap_weight_key(key, old_index_to_new_index): destination_shard_path.name for key in kept_keys}


def _patch_config_json(
    source_model_directory: Path,
    destination_model_directory: Path,
    num_hidden_layers: int,
) -> None:
    config_path = source_model_directory / "config.json"
    if not config_path.exists():
        print("[warn] config.json not found, skipping.", file=sys.stderr)
        return
    model_config = json.loads(config_path.read_text())
    for config_key in _LAYER_COUNT_CONFIG_KEYS:
        if config_key in model_config:
            print(f"  config.json: {config_key} {model_config[config_key]} -> {num_hidden_layers}")
            model_config[config_key] = num_hidden_layers
    (destination_model_directory / "config.json").write_text(json.dumps(model_config, indent=2))


def shrink_model(
    source_model_directory: Path,
    destination_model_directory: Path,
    test_mode: bool = False,
) -> None:
    """
    Shrink a HuggingFace safetensors model to 1 hidden layer.

    :param Path source_model_directory: Source model directory.
    :param Path destination_model_directory: Output directory for the shrunk model.
    :param bool test_mode: If True, skip writing safetensors shards (JSON files only).
    """
    index_file_path = source_model_directory / "model.safetensors.index.json"
    single_shard_path = source_model_directory / "model.safetensors"
    index_metadata: dict = {}

    if index_file_path.exists():
        raw_index = json.loads(index_file_path.read_text())
        weight_map: dict[str, str] = raw_index["weight_map"]
        index_metadata = raw_index.get("metadata", {})
    elif single_shard_path.exists():
        print("No index.json found — single-shard model, scanning keys.")
        with safe_open(str(single_shard_path), framework="pt", device="cpu") as shard_file:
            all_keys = list(shard_file.keys())
        weight_map = dict.fromkeys(all_keys, "model.safetensors")
    else:
        raise FileNotFoundError(
            f"Neither model.safetensors.index.json nor model.safetensors found in {source_model_directory}"
        )

    all_layer_indices = _detect_all_layer_indices(weight_map)
    print(f"Detected {len(all_layer_indices)} layers: {all_layer_indices[0]} ... {all_layer_indices[-1]}")

    kept_layer_indices: set[int] = {all_layer_indices[0]}
    old_index_to_new_index: dict[int, int] = {all_layer_indices[0]: 0}
    print(f"Keeping layer {all_layer_indices[0]}, remapping to index 0.")

    shard_to_keys: dict[str, list[str]] = defaultdict(list)
    for weight_key, shard_filename in weight_map.items():
        shard_to_keys[shard_filename].append(weight_key)

    destination_model_directory.mkdir(parents=True, exist_ok=True)

    new_weight_map: dict[str, str] = {}
    total_kept = 0
    total_dropped = 0

    for shard_filename, shard_keys in sorted(shard_to_keys.items()):
        kept_keys = [key for key in shard_keys if _should_keep_weight(key, kept_layer_indices)]
        total_kept += len(kept_keys)
        total_dropped += len(shard_keys) - len(kept_keys)
        if not kept_keys:
            continue
        if not test_mode:
            shard_fragment = _process_shard(
                source_model_directory / shard_filename,
                destination_model_directory / shard_filename,
                kept_layer_indices,
                old_index_to_new_index,
                shard_keys,
            )
            new_weight_map.update(shard_fragment)
        else:
            for weight_key in kept_keys:
                new_weight_map[_remap_weight_key(weight_key, old_index_to_new_index)] = shard_filename

    print(f"  keys: kept {total_kept}, dropped {total_dropped}")

    if index_file_path.exists():
        new_index = {"metadata": index_metadata, "weight_map": new_weight_map}
        (destination_model_directory / "model.safetensors.index.json").write_text(json.dumps(new_index, indent=2))
        print(f"  Written index.json ({len(new_weight_map)} keys)")

    _patch_config_json(source_model_directory, destination_model_directory, num_hidden_layers=1)

    shard_filenames: set[str] = set(shard_to_keys.keys())
    files_to_skip = {"model.safetensors.index.json", "config.json"} | shard_filenames

    for source_file in source_model_directory.iterdir():
        if source_file.name in files_to_skip or source_file.name.endswith(".safetensors"):
            continue
        if test_mode and not source_file.name.endswith(".json"):
            continue
        print(f"  Copying {source_file.name}")
        destination_path = destination_model_directory / source_file.name
        if source_file.is_dir():
            shutil.copytree(source_file, destination_path, dirs_exist_ok=True)
        else:
            shutil.copy2(source_file, destination_path)

    print(f"Done. Shrunk model saved to: {destination_model_directory}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Shrink a HuggingFace safetensors model to 1 hidden layer for debugging. "
            "Reads model.safetensors.index.json to identify layers and rewrites only "
            "the necessary shards — the full model is never loaded into memory."
        )
    )
    parser.add_argument(
        "--src",
        required=True,
        type=str,
        help="Path to the source model directory. Example: '/models/Llama-3.1-8B-Instruct'.",
    )
    parser.add_argument(
        "--dst",
        required=True,
        type=str,
        help="Output directory for the 1-layer model. Created if it does not exist.",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Skip writing safetensors shards; produce JSON files only for fast structural validation.",
    )
    arguments = parser.parse_args()
    shrink_model(
        source_model_directory=Path(arguments.src),
        destination_model_directory=Path(arguments.dst),
        test_mode=arguments.test,
    )


if __name__ == "__main__":
    main()
