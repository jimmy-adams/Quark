#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Unit tests for _find_missing_weights_from_source in quark.torch.export.safetensors.

Covers the edge-case branches: tqdm unavailable, HuggingFace model-ID resolution
(success and failure), source checkpoint missing, single-file / sharded source
checkpoints, and the ignore-pattern matching rules.
"""

import json
import types
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file

from quark.torch.export import safetensors as safetensors_module
from quark.torch.export.safetensors import _find_missing_weights_from_source

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_model(name_or_path=None, ignore_patterns=None):
    """Return a minimal fake nn.Module with .config._name_or_path set."""
    model = types.SimpleNamespace()
    if name_or_path is not None:
        model.config = types.SimpleNamespace(_name_or_path=name_or_path)
    else:
        model.config = None
    if ignore_patterns is not None:
        model._keys_to_ignore_on_load_unexpected = ignore_patterns
    return model


def _write_single_safetensors(directory: Path, tensors: dict[str, torch.Tensor]) -> None:
    save_file(tensors, str(directory / "model.safetensors"))


def _write_sharded_safetensors(
    directory: Path,
    shards: list[dict[str, torch.Tensor]],
) -> None:
    """Write multiple shard files and a matching index.json."""
    total = 0
    weight_map: dict[str, str] = {}
    for i, shard in enumerate(shards, start=1):
        fname = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        save_file(shard, str(directory / fname))
        for k, t in shard.items():
            weight_map[k] = fname
            total += t.numel() * t.element_size()
    index = {"metadata": {"total_size": total}, "weight_map": weight_map}
    (directory / "model.safetensors.index.json").write_text(json.dumps(index))


# ---------------------------------------------------------------------------
# Tests — early-return guard rails
# ---------------------------------------------------------------------------


def test_no_config_returns_early(tmp_path):
    """_find_missing_weights_from_source must return {} when model.config is None."""
    model = _make_model(name_or_path=None)  # config = None
    assert _find_missing_weights_from_source(model, existing_keys=set()) == {}


def test_empty_name_or_path_returns_early(tmp_path):
    """Empty string _name_or_path must trigger early return with a warning."""
    model = _make_model(name_or_path="")
    assert _find_missing_weights_from_source(model, existing_keys=set()) == {}


def test_source_dir_has_no_safetensors_returns_early(tmp_path):
    """
    When source_model_dir contains no safetensors files, _find_missing_weights_from_source
    must log a warning and return {} without raising.
    """
    source_dir = tmp_path / "source_empty"
    source_dir.mkdir()  # no files

    model = _make_model(name_or_path=str(source_dir))
    assert _find_missing_weights_from_source(model, existing_keys={"weight"}) == {}


# ---------------------------------------------------------------------------
# Tests — HuggingFace model-ID resolution via transformers.utils.cached_file
# ---------------------------------------------------------------------------


def test_model_id_resolved_via_cached_file(tmp_path):
    """
    When _name_or_path is not a local path, _find_missing_weights_from_source must attempt
    to resolve it through transformers.utils.cached_file.
    """
    source_dir = tmp_path / "hf_cache" / "snapshots" / "abc123"
    source_dir.mkdir(parents=True)
    # source has one extra tensor missing from existing_keys
    _write_single_safetensors(source_dir, {"weight": torch.ones(4), "mtp.extra": torch.zeros(2)})

    model = _make_model(name_or_path="SomeOrg/some-model-that-is-not-a-local-path")

    fake_config_path = str(source_dir / "config.json")

    # cached_file is imported inside the function body, so patch at its definition site.
    with patch("transformers.utils.cached_file", return_value=fake_config_path):
        missing = _find_missing_weights_from_source(model, existing_keys={"weight"})

    assert set(missing.keys()) == {"mtp.extra"}
    assert torch.equal(missing["mtp.extra"], torch.zeros(2))


def test_model_id_cached_file_raises_propagates(tmp_path):
    """When cached_file raises (model not in local cache), the error propagates —
    the source checkpoint is expected to be resolvable, so failing loudly is correct.
    """
    model = _make_model(name_or_path="NonExistentOrg/NonExistentModel")

    # cached_file is imported inside the function body, so patch at its definition site.
    with patch("transformers.utils.cached_file", side_effect=OSError("not cached")), pytest.raises(OSError):
        _find_missing_weights_from_source(model, existing_keys={"weight"})


# ---------------------------------------------------------------------------
# Tests — tqdm unavailable (lines 22-23)
# ---------------------------------------------------------------------------


def test_find_missing_weights_works_without_tqdm(tmp_path, monkeypatch):
    """
    _find_missing_weights_from_source must work correctly even when tqdm is not installed.
    """
    # Simulate tqdm being absent by forcing _tqdm to None in the module
    monkeypatch.setattr(safetensors_module, "_tqdm", None)

    source_dir = tmp_path / "source"
    source_dir.mkdir()
    _write_single_safetensors(source_dir, {"weight": torch.ones(4), "mtp.layer.w": torch.zeros(2)})

    model = _make_model(name_or_path=str(source_dir))
    missing = _find_missing_weights_from_source(model, existing_keys={"weight"})

    assert "mtp.layer.w" in missing


# ---------------------------------------------------------------------------
# Tests — single-file source (happy path)
# ---------------------------------------------------------------------------


def test_missing_mtp_weights_are_found(tmp_path):
    """
    When the source has mtp.* weights absent from existing_keys, they must be returned.
    """
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    source_tensors = {
        "model.weight": torch.ones(4),
        "mtp.0.weight": torch.full((3,), 2.0),
        "mtp.1.bias": torch.zeros(3),
    }
    _write_single_safetensors(source_dir, source_tensors)

    model = _make_model(name_or_path=str(source_dir))
    missing = _find_missing_weights_from_source(model, existing_keys={"model.weight"})

    assert set(missing.keys()) == {"mtp.0.weight", "mtp.1.bias"}
    assert torch.equal(missing["mtp.0.weight"], source_tensors["mtp.0.weight"])


def test_no_missing_weights_returns_empty(tmp_path):
    """When no weights are missing, an empty dict must be returned."""
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    _write_single_safetensors(source_dir, {"weight": torch.ones(4)})

    model = _make_model(name_or_path=str(source_dir))
    missing = _find_missing_weights_from_source(model, existing_keys={"weight"})

    assert missing == {}


def test_explicit_empty_ignore_patterns_finds_nothing(tmp_path):
    """
    When model._keys_to_ignore_on_load_unexpected == [], no weights should be
    returned even if they are missing from existing_keys.
    """
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    _write_single_safetensors(source_dir, {"weight": torch.ones(4), "mtp.0.w": torch.zeros(2)})

    model = _make_model(name_or_path=str(source_dir), ignore_patterns=[])
    missing = _find_missing_weights_from_source(model, existing_keys={"weight"})

    assert "mtp.0.w" not in missing


# ---------------------------------------------------------------------------
# Tests — sharded source checkpoint
# ---------------------------------------------------------------------------


def test_sharded_source_missing_weights_are_found(tmp_path):
    """_find_missing_weights_from_source works correctly when the source checkpoint is sharded."""
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    _write_sharded_safetensors(
        source_dir,
        [
            {"shard1.weight": torch.ones(4)},
            {"shard2.weight": torch.ones(4), "mtp.extra": torch.full((2,), 7.0)},
        ],
    )

    model = _make_model(name_or_path=str(source_dir))
    missing = _find_missing_weights_from_source(model, existing_keys={"shard1.weight", "shard2.weight"})

    assert set(missing.keys()) == {"mtp.extra"}
    assert torch.equal(missing["mtp.extra"], torch.full((2,), 7.0))
