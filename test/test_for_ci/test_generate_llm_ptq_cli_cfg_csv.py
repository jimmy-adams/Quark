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

    sys.modules.pop("tools.ci.generate_llm_ptq_cli_cfg_csv", None)
    return importlib.import_module("tools.ci.generate_llm_ptq_cli_cfg_csv")


def _read_rows(csv_path):
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_parse_and_resolve_quant_algo_branches():
    module = _load_module()

    assert module._parse_quant_algo("") == ""
    assert module._parse_quant_algo("--quant_algo awq --seq_len 512") == "awq"
    assert module._parse_quant_algo("--seq_len 512") == ""

    assert module._resolve_quant_algo({"quant_algo": "gptq"}) == "gptq"
    assert module._resolve_quant_algo({"base_params": "--quant_algo awq"}) == "awq"
    assert module._resolve_quant_algo({"quant_algo": "NONE"}) == ""
    assert module._resolve_quant_algo({}) == ""


def _write_yaml(path):
    path.write_text(
        "\n".join(
            [
                "include:",
                # Same cfg_name, two schemes -> two distinct rows.
                "  - cfg_name: cfgA",
                "    quant_scheme: s1",
                "    quant_algo: awq",
                "    base_params: --num_calib_data 128",
                "    model_name: model_a",
                "  - cfg_name: cfgA",
                "    quant_scheme: s2",
                "    base_params: --quant_algo gptq",
                "    model_name: model_b",
                "",
            ]
        ),
        encoding="utf-8",
    )


def test_generate_stage_csv_cli(tmp_path, capsys):
    module = _load_module()

    yaml_path = tmp_path / "cli_matrix.yaml"
    csv_path = tmp_path / "cli_out.csv"
    _write_yaml(yaml_path)

    # Missing file is skipped; the real file is processed.
    module.generate_stage_csv([str(tmp_path / "missing.yaml"), str(yaml_path)], str(csv_path))

    rows = _read_rows(csv_path)
    by_key = {(r["config_name"], r["quant_scheme"]): r for r in rows}

    assert set(rows[0].keys()) == {
        "config_name",
        "quant_scheme",
        "quant_algo",
        "base_params",
        "hf_models",
        "model_count",
        "source_file",
    }

    row_a = by_key[("cfgA", "s1")]
    assert row_a["quant_algo"] == "awq"
    assert row_a["hf_models"] == "model_a"
    assert row_a["model_count"] == "1"

    row_b = by_key[("cfgA", "s2")]
    assert row_b["quant_algo"] == "gptq"  # parsed from base_params
    assert row_b["hf_models"] == "model_b"

    stdout = capsys.readouterr().out
    assert "does not exist, skipping" in stdout
    assert "CSV file generated" in stdout
