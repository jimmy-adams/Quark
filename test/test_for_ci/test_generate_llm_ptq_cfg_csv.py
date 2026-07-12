#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import csv
import importlib
import sys
from pathlib import Path


def _load_module():
    repo_root = Path(__file__).resolve().parents[2]
    repo_root_str = str(repo_root)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)

    sys.modules.pop("tools.ci.generate_llm_ptq_cfg_csv", None)
    return importlib.import_module("tools.ci.generate_llm_ptq_cfg_csv")


def _read_rows(csv_path):
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_parse_and_resolve_quant_algo_branches():
    module = _load_module()

    # _parse_quant_algo: empty input, an inline flag, and a string without the flag.
    assert module._parse_quant_algo("") == ""
    assert module._parse_quant_algo("--num_calib_data 128 --quant_algo awq --seq_len 512") == "awq"
    assert module._parse_quant_algo("--num_calib_data 128 --seq_len 512") == ""

    # _resolve_quant_algo: explicit field wins, falls back to base_params, and
    # normalises an explicit "None" (any case) to an empty string.
    assert module._resolve_quant_algo({"quant_algo": "awq"}) == "awq"
    assert module._resolve_quant_algo({"base_params": "--quant_algo gptq"}) == "gptq"
    assert module._resolve_quant_algo({"quant_algo": "None"}) == ""
    assert module._resolve_quant_algo({}) == ""


def _write_yaml(path):
    path.write_text(
        "\n".join(
            [
                "include:",
                # Same cfg_name but two different schemes must not be collapsed.
                "  - cfg_name: cfgA",
                "    quant_scheme: s1",
                "    quant_algo: awq",
                "    base_params: --num_calib_data 128",
                "    export_format: hf_format",
                "    model_name: model_hf",
                "  - cfg_name: cfgA",
                "    quant_scheme: s2",
                "    quant_algo: awq",
                "    base_params: --num_calib_data 128",
                "    export_format: onnx",
                "    model_name: model_onnx",
                # quant_algo omitted -> resolved from inline base_params flag.
                "  - cfg_name: cfgB",
                "    quant_scheme: s3",
                "    base_params: --quant_algo gptq --seq_len 2048",
                "    export_format: gguf",
                "    model_name: model_gguf",
                # export_format empty -> counted as a plain quant model.
                "  - cfg_name: cfgC",
                "    quant_scheme: s4",
                "    quant_algo: none",
                '    export_format: ""',
                "    model_name: model_quant",
                # Explicit model-list keys exercise the extend branches.
                "  - cfg_name: cfgD",
                "    quant_scheme: s5",
                "    quant_algo: smoothquant",
                "    hf_models: [extra_hf]",
                "    quant_models: [extra_quant]",
                "    onnx_models: [extra_onnx]",
                "    gguf_models: [extra_gguf]",
                "",
            ]
        ),
        encoding="utf-8",
    )


def test_generate_stage_csv_keys_by_full_tuple_and_buckets_models(tmp_path, capsys):
    module = _load_module()

    yaml_path = tmp_path / "matrix.yaml"
    csv_path = tmp_path / "out.csv"
    _write_yaml(yaml_path)

    # A non-existent path is skipped with a warning; a valid path is processed.
    module.generate_stage_csv([str(tmp_path / "missing.yaml"), str(yaml_path)], str(csv_path))

    rows = _read_rows(csv_path)
    by_key = {(r["config_name"], r["quant_scheme"]): r for r in rows}

    # cfgA/s1 and cfgA/s2 stay as two distinct rows (not collapsed on cfg_name).
    assert ("cfgA", "s1") in by_key
    assert ("cfgA", "s2") in by_key

    hf_row = by_key[("cfgA", "s1")]
    assert hf_row["quant_algo"] == "awq"
    assert hf_row["hf_models"] == "model_hf"
    assert hf_row["model_count"] == "1"

    assert by_key[("cfgA", "s2")]["onnx_models"] == "model_onnx"

    gptq_row = by_key[("cfgB", "s3")]
    assert gptq_row["quant_algo"] == "gptq"  # parsed from base_params
    assert gptq_row["gguf_models"] == "model_gguf"

    none_row = by_key[("cfgC", "s4")]
    assert none_row["quant_algo"] == ""  # "none" normalised away
    assert none_row["quant_models"] == "model_quant"

    extend_row = by_key[("cfgD", "s5")]
    assert extend_row["hf_models"] == "extra_hf"
    assert extend_row["quant_models"] == "extra_quant"
    assert extend_row["onnx_models"] == "extra_onnx"
    assert extend_row["gguf_models"] == "extra_gguf"
    assert extend_row["model_count"] == "4"

    stdout = capsys.readouterr().out
    assert "does not exist, skipping" in stdout
    assert "CSV file generated" in stdout
