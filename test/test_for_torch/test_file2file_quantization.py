# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import json
from pathlib import Path

import pytest
import torch

from quark.torch.quantization.config.config import QConfig, QLayerConfig
from quark.torch.quantization.file2file_quantization import (
    _build_exclude_aware_quant_config,
    _collect_tensor_names_matching_quark_exclude,
    _convert_linear_weight_tensor_name_to_module_name,
    _convert_linear_weight_tensor_names_to_module_names,
    _export_config,
    _export_quant_config,
    _get_non_quantized_tensor_names_from_model_safetensors,
    _load_safetensor_with_recover,
    _quantize_and_save_safetensor_shard,
    _recover_compressed_tensors_weights,
    _recover_fp8_weights,
    quantize_model_per_safetensor,
)


class _FakeSlice:
    def __init__(self, dtype_name: str) -> None:
        self._dtype_name = dtype_name

    def get_dtype(self) -> str:
        return self._dtype_name


class _FakeSafeOpen:
    def __init__(
        self,
        tensor_map: dict[str, torch.Tensor],
        dtype_name_map: dict[str, str] | None = None,
    ) -> None:
        self.tensor_map = tensor_map
        self.dtype_name_map = dtype_name_map or {}

    def __enter__(self) -> "_FakeSafeOpen":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore[no-untyped-def]
        return None

    def keys(self) -> list[str]:
        return list(self.tensor_map.keys())

    def get_tensor(self, tensor_name: str) -> torch.Tensor:
        return self.tensor_map[tensor_name]

    def get_slice(self, tensor_name: str) -> _FakeSlice:
        return _FakeSlice(self.dtype_name_map[tensor_name])


def _build_minimal_quant_config(exclude: list[str] | None = None) -> QConfig:
    return QConfig(global_quant_config=QLayerConfig(), exclude=exclude or [])


def test_convert_linear_weight_name_helpers_cover_module_name_conversion() -> None:
    assert _convert_linear_weight_tensor_name_to_module_name("model.layers.0.q_proj.weight") == "model.layers.0.q_proj"
    module_names = _convert_linear_weight_tensor_names_to_module_names(
        [
            "model.layers.0.q_proj.weight",
            "model.layers.1.norm.weight",
            "model.embed_tokens.weight",
        ]
    )
    assert module_names == {"model.layers.0.q_proj"}


def test_recover_compressed_tensors_weights_respects_keep_original_tensor_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeQuantizationConfig:
        @staticmethod
        def model_validate(config_dict: dict) -> dict:  # type: ignore[no-untyped-def]
            return config_dict

    class _FakeQuantizationArgs:
        def __init__(self, **kwargs) -> None:  # type: ignore[no-untyped-def]
            self.kwargs = kwargs

    class _FakeQuantizationScheme:
        def __init__(self, targets: list[str], weights: _FakeQuantizationArgs) -> None:
            self.targets = targets
            self.weights = weights

    class _FakeCompressionImpl:
        compression_param_names = ("weight_scale",)

        def decompress(self, *_args, **_kwargs):  # type: ignore[no-untyped-def]
            return []

    class _FakeModelCompressor:
        def __init__(self, quantization_config: dict) -> None:
            self.quantization_config = quantization_config
            self.quantization_compressor = {"dense": _FakeCompressionImpl()}

    fake_tensor_map = {
        "model.layers.0.q_proj.weight_scale": torch.tensor([1.0]),
        "model.layers.0.q_proj.weight": torch.tensor([2.0]),
        "model.layers.0.q_proj.bias": torch.tensor([3.0]),
    }

    def fake_safe_open(_path: str, framework: str, device: str) -> _FakeSafeOpen:
        assert framework == "pt"
        assert isinstance(device, str)
        return _FakeSafeOpen(fake_tensor_map)

    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization.QuantizationConfig",
        _FakeQuantizationConfig,
        raising=False,
    )
    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization.QuantizationArgs",
        _FakeQuantizationArgs,
        raising=False,
    )
    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization.QuantizationScheme",
        _FakeQuantizationScheme,
        raising=False,
    )
    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization.ModelCompressor",
        _FakeModelCompressor,
        raising=False,
    )
    monkeypatch.setattr("quark.torch.quantization.file2file_quantization.safe_open", fake_safe_open)

    recovered_tensors = _recover_compressed_tensors_weights(
        safetensor_path="dummy.safetensors",
        quant_config=_build_minimal_quant_config(),
        hf_quant_config_dict={
            "quant_method": "compressed-tensors",
            "format": "dense",
            "config_groups": {
                "group_0": {
                    "weights": {
                        "num_bits": 8,
                        "type": "int",
                        "strategy": "tensor",
                        "group_size": 128,
                        "symmetric": True,
                    }
                }
            },
        },
        device="cpu",
        keep_excluded_layers_as_original_model_state=True,
        keep_original_model_state_tensor_names_set={"model.layers.0.q_proj.weight"},
    )
    assert "model.layers.0.q_proj.weight_scale" in recovered_tensors
    assert "model.layers.0.q_proj.weight" in recovered_tensors
    assert recovered_tensors["model.layers.0.q_proj.bias"].item() == 3.0


def test_get_non_quantized_tensor_names_skips_scale_and_ignores_failed_shards(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_get_safetensor_files(_path: str) -> list[str]:
        return ["ok.safetensors", "bad.safetensors"]

    def fake_safe_open(file_path: str, framework: str):  # type: ignore[no-untyped-def]
        assert framework == "pt"
        if file_path == "bad.safetensors":
            raise RuntimeError("broken shard")
        return _FakeSafeOpen(
            tensor_map={
                "model.layers.0.q_proj.weight": torch.tensor([1.0]),
                "model.layers.0.q_proj.weight_scale": torch.tensor([1.0]),
            },
            dtype_name_map={
                "model.layers.0.q_proj.weight": "F16",
                "model.layers.0.q_proj.weight_scale": "F16",
            },
        )

    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization._get_safetensor_files", fake_get_safetensor_files
    )
    monkeypatch.setattr("quark.torch.quantization.file2file_quantization.safe_open", fake_safe_open)

    tensor_names = _get_non_quantized_tensor_names_from_model_safetensors("unused")
    assert tensor_names == {"model.layers.0.q_proj.weight"}


def test_collect_tensor_names_matching_quark_exclude_ignores_failed_shards(monkeypatch: pytest.MonkeyPatch) -> None:
    quant_config = _build_minimal_quant_config(exclude=["*.q_proj"])

    def fake_get_safetensor_files(_path: str) -> list[str]:
        return ["ok.safetensors", "bad.safetensors"]

    def fake_safe_open(file_path: str, framework: str):  # type: ignore[no-untyped-def]
        assert framework == "pt"
        if file_path == "bad.safetensors":
            raise RuntimeError("broken shard")
        return _FakeSafeOpen(
            tensor_map={
                "model.layers.0.q_proj.weight": torch.tensor([1.0]),
                "model.layers.0.q_proj.bias": torch.tensor([1.0]),
            }
        )

    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization._get_safetensor_files", fake_get_safetensor_files
    )
    monkeypatch.setattr("quark.torch.quantization.file2file_quantization.safe_open", fake_safe_open)

    excluded_tensors = _collect_tensor_names_matching_quark_exclude("unused", quant_config)
    assert excluded_tensors == {"model.layers.0.q_proj.weight"}


def test_recover_fp8_weights_validates_quant_method() -> None:
    with pytest.raises(ValueError, match="Expected FP8 quantization config"):
        _recover_fp8_weights(
            safetensor_path="dummy.safetensors",
            quant_config=_build_minimal_quant_config(),
            hf_quant_config_dict={"quant_method": "awq"},
            device="cpu",
            keep_excluded_layers_as_original_model_state=False,
        )


def test_recover_fp8_weights_keeps_excluded_layers_in_original_format(monkeypatch: pytest.MonkeyPatch) -> None:
    tensor_map = {
        "model.layers.0.q_proj.weight": torch.ones((2, 2), dtype=torch.float16),
        "model.layers.0.q_proj.weight_scale_inv": torch.full((2, 2), 2.0, dtype=torch.float16),
    }

    def fake_safe_open(_path: str, framework: str, device: str):  # type: ignore[no-untyped-def]
        assert framework == "pt"
        assert isinstance(device, str)
        return _FakeSafeOpen(tensor_map=tensor_map)

    monkeypatch.setattr("quark.torch.quantization.file2file_quantization.safe_open", fake_safe_open)

    recovered_tensors = _recover_fp8_weights(
        safetensor_path="dummy.safetensors",
        quant_config=_build_minimal_quant_config(),
        hf_quant_config_dict={"quant_method": "fp8"},
        device="cpu",
        keep_excluded_layers_as_original_model_state=True,
        keep_original_model_state_tensor_names_set={"model.layers.0.q_proj.weight"},
    )
    assert "model.layers.0.q_proj.weight" in recovered_tensors
    assert "model.layers.0.q_proj.weight_scale" in recovered_tensors


@pytest.mark.parametrize(
    ("quant_method", "expected_dispatch"),
    [
        pytest.param("fp8", "fp8", id="dispatch-fp8"),
        pytest.param("compressed-tensors", "compressed", id="dispatch-compressed-tensors"),
    ],
)
def test_load_safetensor_with_recover_dispatches_by_quant_method(
    monkeypatch: pytest.MonkeyPatch, quant_method: str, expected_dispatch: str
) -> None:
    dispatch_record: dict[str, str] = {}

    def fake_get_quantization_config(_hf_model_config: dict) -> dict[str, str]:
        return {"quant_method": quant_method}

    def fake_recover_fp8(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        dispatch_record["method"] = "fp8"
        return {"fp8.weight": torch.tensor([1.0])}

    def fake_recover_compressed(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        dispatch_record["method"] = "compressed"
        return {"compressed.weight": torch.tensor([1.0])}

    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization._get_quantization_config",
        fake_get_quantization_config,
    )
    monkeypatch.setattr("quark.torch.quantization.file2file_quantization._recover_fp8_weights", fake_recover_fp8)
    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization._recover_compressed_tensors_weights",
        fake_recover_compressed,
    )

    _ = _load_safetensor_with_recover(
        safetensor_path="dummy.safetensors",
        quant_config=_build_minimal_quant_config(),
        device="cpu",
        keep_excluded_layers_as_original_model_state=False,
        hf_model_config={"quantization_config": {"quant_method": quant_method}},
    )
    assert dispatch_record["method"] == expected_dispatch


def test_quantize_and_save_safetensor_shard_handles_preexisting_packed_and_scale_keys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    loaded_tensors = {
        "model.layers.0.q_proj.weight_packed": torch.tensor([0], dtype=torch.uint8),
        "model.layers.0.q_proj.weight_shape": torch.tensor([1], dtype=torch.int32),
        "model.layers.0.q_proj.weight_scale": torch.tensor([1.0], dtype=torch.float32),
        "model.layers.0.q_proj.weight": torch.tensor([[2.0]], dtype=torch.float32),
        "model.layers.0.q_proj.bias": torch.tensor([3.0], dtype=torch.float32),
    }
    saved_payload: dict[str, torch.Tensor] = {}

    def fake_load_safetensor_with_recover(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        return loaded_tensors

    def fake_get_layer_quant_config_by_tensor_name(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        return None

    def fake_empty_cache_if_cuda(_device: str) -> None:
        return None

    def fake_save_file(tensor_map: dict[str, torch.Tensor], _output_path: str) -> None:
        saved_payload.update(tensor_map)

    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization._load_safetensor_with_recover",
        fake_load_safetensor_with_recover,
    )
    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization._get_layer_quant_config_by_tensor_name",
        fake_get_layer_quant_config_by_tensor_name,
    )
    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization._empty_cache_if_cuda", fake_empty_cache_if_cuda
    )
    monkeypatch.setattr("quark.torch.quantization.file2file_quantization.save_file", fake_save_file)
    monkeypatch.setattr("os.path.getsize", lambda _path: 1024)

    output_weight_map: dict[str, str] = {}
    _quantize_and_save_safetensor_shard(
        safetensor_path="model-00001.safetensors",
        export_path=str(tmp_path),
        quant_config=_build_minimal_quant_config(),
        device="cpu",
        keep_excluded_layers_as_original_model_state=False,
        output_weight_map=output_weight_map,
    )

    assert "model.layers.0.q_proj.weight_packed" not in saved_payload
    assert "model.layers.0.q_proj.weight_shape" not in saved_payload
    assert "model.layers.0.q_proj.weight_scale" in saved_payload
    assert "model.layers.0.q_proj.weight" in saved_payload
    assert "model.layers.0.q_proj.bias" in saved_payload


def test_quantize_model_per_safetensor_builds_keep_original_tensor_name_set(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    quant_config = _build_minimal_quant_config(exclude=["*.q_proj"])
    recorded_keep_set: set[str] = set()

    def fake_get_hf_model_config(_path: str) -> dict:
        return {"torch_dtype": "float16"}

    def fake_get_quantization_config(_hf_model_config: dict) -> None:
        return None

    def fake_get_safetensor_files(_path: str) -> list[str]:
        return ["model-00001.safetensors"]

    def fake_get_non_quantized(_path: str) -> set[str]:
        return {"model.layers.0.q_proj.weight"}

    def fake_collect_excluded(_path: str, _config: QConfig) -> set[str]:
        return {"model.layers.0.q_proj.weight", "model.layers.1.q_proj.weight"}

    def fake_quantize_shard(**kwargs) -> None:  # type: ignore[no-untyped-def]
        recorded_keep_set.update(kwargs["keep_original_model_state_tensor_names_set"])

    def fake_build_exclude_aware_quant_config(
        _pretrained_model_path: str,
        input_quant_config: QConfig,
        _hf_model_config: dict,
        _keep_excluded_layers_as_original_model_state: bool,
    ) -> QConfig:
        return input_quant_config

    def fake_export_config(*_args, **_kwargs) -> None:  # type: ignore[no-untyped-def]
        return None

    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization._get_hf_model_config", fake_get_hf_model_config
    )
    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization._get_quantization_config",
        fake_get_quantization_config,
    )
    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization._get_safetensor_files", fake_get_safetensor_files
    )
    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization._get_non_quantized_tensor_names_from_model_safetensors",
        fake_get_non_quantized,
    )
    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization._collect_tensor_names_matching_quark_exclude",
        fake_collect_excluded,
    )
    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization._quantize_and_save_safetensor_shard",
        fake_quantize_shard,
    )
    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization._build_exclude_aware_quant_config",
        fake_build_exclude_aware_quant_config,
    )
    monkeypatch.setattr("quark.torch.quantization.file2file_quantization._export_config", fake_export_config)

    quantize_model_per_safetensor(
        pretrained_model_path="unused-pretrained-path",
        quant_config=quant_config,
        save_path=str(tmp_path / "export"),
        keep_excluded_layers_as_original_model_state=True,
        device="cpu",
    )
    assert recorded_keep_set == {"model.layers.1.q_proj.weight"}


def test_quantize_model_per_safetensor_restores_default_dtype_on_fp8_cpu_early_return(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_default_dtype = torch.get_default_dtype()

    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization._get_hf_model_config",
        lambda _path: {"torch_dtype": "float16"},
    )
    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization._get_quantization_config",
        lambda _hf_model_config: {"quant_method": "fp8"},
    )

    try:
        quantize_model_per_safetensor(
            pretrained_model_path="unused-pretrained-path",
            quant_config=_build_minimal_quant_config(),
            save_path="unused-export-path",
            keep_excluded_layers_as_original_model_state=False,
            device="cpu",
        )
        assert torch.get_default_dtype() == original_default_dtype
    finally:
        torch.set_default_dtype(original_default_dtype)


def test_quantize_model_per_safetensor_restores_default_dtype_when_processing_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_default_dtype = torch.get_default_dtype()

    def fake_get_hf_model_config(_path: str) -> dict[str, str]:
        return {"torch_dtype": "float16"}

    def fake_get_quantization_config(_hf_model_config: dict[str, str]) -> None:
        return None

    def fake_get_safetensor_files(_path: str) -> list[str]:
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization._get_hf_model_config",
        fake_get_hf_model_config,
    )
    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization._get_quantization_config",
        fake_get_quantization_config,
    )
    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization._get_safetensor_files",
        fake_get_safetensor_files,
    )

    try:
        with pytest.raises(RuntimeError, match="synthetic failure"):
            quantize_model_per_safetensor(
                pretrained_model_path="unused-pretrained-path",
                quant_config=_build_minimal_quant_config(),
                save_path="unused-export-path",
                keep_excluded_layers_as_original_model_state=False,
                device="cpu",
            )
        assert torch.get_default_dtype() == original_default_dtype
    finally:
        torch.set_default_dtype(original_default_dtype)


def test_export_quant_config_writes_sorted_exclude_list(tmp_path: Path) -> None:
    quant_config = _build_minimal_quant_config(exclude=["z.block", "a.block"])
    _export_quant_config(
        hf_model_config={"architectures": ["DummyForCausalLM"]},
        quant_config=quant_config,
        save_path=str(tmp_path),
    )
    with open(tmp_path / "config.json", encoding="utf-8") as file:
        output_config = json.load(file)
    assert output_config["quantization_config"]["exclude"] == ["a.block", "z.block"]


def test_build_exclude_aware_quant_config_returns_sorted_excludes_when_not_keeping_original(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    quant_config = _build_minimal_quant_config(exclude=["*.q_proj"])
    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization._collect_tensor_names_matching_quark_exclude",
        lambda *_args, **_kwargs: {"model.layers.3.q_proj.weight", "model.layers.1.q_proj.weight"},
    )

    updated_config = _build_exclude_aware_quant_config(
        pretrained_model_path="unused",
        quant_config=quant_config,
        hf_model_config={"quantization_config": {}},
        keep_excluded_layers_as_original_model_state=False,
    )
    assert updated_config.exclude == ["model.layers.1.q_proj", "model.layers.3.q_proj"]


@pytest.mark.parametrize(
    ("hf_quantization_config", "expected_message"),
    [
        pytest.param(
            {"activation_scheme": "dynamic", "weight_block_size": [128, 128]},
            "The 'fmt' field is missing",
            id="missing-fmt",
        ),
        pytest.param(
            {"fmt": "unsupported", "activation_scheme": "dynamic", "weight_block_size": [128, 128]},
            "Unsupported quantization format",
            id="unsupported-fmt",
        ),
        pytest.param(
            {"fmt": "e4m3", "activation_scheme": "static", "weight_block_size": [128, 128]},
            "Only dynamic activation scheme is supported",
            id="non-dynamic-activation",
        ),
        pytest.param(
            {"fmt": "e4m3", "activation_scheme": "dynamic"},
            "Only per-block quantization is currently supported",
            id="missing-weight-block-size",
        ),
    ],
)
def test_build_exclude_aware_quant_config_validates_source_quantization_config(
    monkeypatch: pytest.MonkeyPatch,
    hf_quantization_config: dict[str, object],
    expected_message: str,
) -> None:
    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization._collect_tensor_names_matching_quark_exclude",
        lambda *_args, **_kwargs: {"model.layers.0.q_proj.weight"},
    )
    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization._get_non_quantized_tensor_names_from_model_safetensors",
        lambda *_args, **_kwargs: set(),
    )

    with pytest.raises(ValueError, match=expected_message):
        _build_exclude_aware_quant_config(
            pretrained_model_path="unused",
            quant_config=_build_minimal_quant_config(exclude=["*.q_proj"]),
            hf_model_config={"quantization_config": hf_quantization_config},
            keep_excluded_layers_as_original_model_state=True,
        )


def test_build_exclude_aware_quant_config_splits_retained_exclude_and_layer_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    quant_config = _build_minimal_quant_config(exclude=["*.q_proj"])
    quant_config.layer_quant_config = None  # type: ignore[assignment]

    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization._collect_tensor_names_matching_quark_exclude",
        lambda *_args, **_kwargs: {"model.layers.0.q_proj.weight", "model.layers.1.q_proj.weight"},
    )
    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization._get_non_quantized_tensor_names_from_model_safetensors",
        lambda *_args, **_kwargs: {"model.layers.0.q_proj.weight"},
    )

    updated_config = _build_exclude_aware_quant_config(
        pretrained_model_path="unused",
        quant_config=quant_config,
        hf_model_config={
            "quantization_config": {
                "fmt": "e4m3",
                "activation_scheme": "dynamic",
                "weight_block_size": [128, 64],
                "ch_axis": -1,
                "group_size": 64,
                "round_method": "half_even",
                "scale_type": "float",
                "symmetric": True,
            }
        },
        keep_excluded_layers_as_original_model_state=True,
    )

    assert updated_config.exclude == ["model.layers.0.q_proj"]
    assert updated_config.layer_quant_config is not None
    assert "model.layers.1.q_proj" in updated_config.layer_quant_config


def test_export_config_calls_export_quant_config(monkeypatch: pytest.MonkeyPatch) -> None:
    call_record = {"copy_called": False, "index_called": False, "quant_called": False}

    def fake_copy_json_and_py_files(_src: str, _dst: str) -> None:
        call_record["copy_called"] = True

    def fake_export_safetensors_index(_save_path: str, _weight_map: dict[str, str]) -> None:
        call_record["index_called"] = True

    def fake_export_quant_config(_hf_config: dict, _quant_config: QConfig, _save_path: str) -> None:
        call_record["quant_called"] = True

    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization._copy_json_and_py_files",
        fake_copy_json_and_py_files,
    )
    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization._export_safetensors_index",
        fake_export_safetensors_index,
    )
    monkeypatch.setattr(
        "quark.torch.quantization.file2file_quantization._export_quant_config",
        fake_export_quant_config,
    )

    _export_config(
        pretrained_model_path="input-dir",
        quant_config=_build_minimal_quant_config(),
        save_path="output-dir",
        weight_map={"model.layers.0.q_proj.weight": "model-00001.safetensors"},
        hf_model_config={"architectures": ["DummyForCausalLM"]},
    )
    assert call_record == {"copy_called": True, "index_called": True, "quant_called": True}
