#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import importlib
import sys
import types
from pathlib import Path


def _load_analyze_module(monkeypatch):
    repo_root = Path(__file__).resolve().parents[2]
    repo_root_str = str(repo_root)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)

    fake_dashboard_pkg = types.ModuleType("quark_dashboard")
    fake_dashboard_pkg.__path__ = []
    fake_dashboard_api = types.ModuleType("quark_dashboard.api")
    fake_dashboard_api.upload_data = lambda *args, **kwargs: True
    fake_dashboard_pkg.api = fake_dashboard_api

    monkeypatch.setitem(sys.modules, "quark_dashboard", fake_dashboard_pkg)
    monkeypatch.setitem(sys.modules, "quark_dashboard.api", fake_dashboard_api)
    sys.modules.pop("tools.ci.analyze_onnx_reg_results", None)

    return importlib.import_module("tools.ci.analyze_onnx_reg_results")


def _write_golden_csv(tmp_path, config, acc1, acc5):
    golden_file = tmp_path / "golden.csv"
    golden_file.write_text(f",{config}\nacc1,{acc1}\nacc5,{acc5}\n", encoding="utf-8")
    return golden_file


def _patch_to_markdown(monkeypatch, module):
    monkeypatch.setattr(module.pd.DataFrame, "to_markdown", lambda self, index=True: self.to_csv(index=index))


def test_compare_cnn_results_parses_metrics_and_writes_markdown(tmp_path, monkeypatch, capsys):
    module = _load_analyze_module(monkeypatch)
    _patch_to_markdown(monkeypatch, module)
    config = "resnet50"
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    output_csv = tmp_path / "current.md"
    golden_file = _write_golden_csv(tmp_path, config, "76.100", "93.000")

    (log_dir / f"validate_{config}.log").write_text(
        "Validation summary: * Prec@1 76.100 top1 delta Prec@5 93.400\n",
        encoding="utf-8",
    )

    err_count, diff_count, err_df, diff_df = module.compare_cnn_results(
        str(log_dir), str(output_csv), [config], str(golden_file)
    )

    assert err_count == 0
    assert diff_count == 1
    assert err_df.empty
    assert len(diff_df) == 1
    assert diff_df.iloc[0].to_dict() == {
        "target": "acc5",
        "config": config,
        "golden": "93.000",
        "current": "93.400",
        "diff": "rises by 0.400",
    }

    markdown = output_csv.read_text(encoding="utf-8")
    assert config in markdown
    assert "76.100" in markdown
    assert "93.400" in markdown

    stdout = capsys.readouterr().out
    assert "Success to compare_cnn_results" in stdout


def test_compare_cnn_results_marks_missing_log_as_error(tmp_path, monkeypatch, capsys):
    module = _load_analyze_module(monkeypatch)
    _patch_to_markdown(monkeypatch, module)
    config = "resnet50"
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    output_csv = tmp_path / "current.md"
    golden_file = _write_golden_csv(tmp_path, config, "76.100", "93.000")

    err_count, diff_count, err_df, diff_df = module.compare_cnn_results(
        str(log_dir), str(output_csv), [config], str(golden_file)
    )

    assert err_count == 1
    assert diff_count == 0
    assert diff_df.empty
    assert err_df.at["acc1", config] == "ERROR"
    assert err_df.at["acc5", config] == "ERROR"
    assert output_csv.exists()

    stdout = capsys.readouterr().out
    assert f"Did not found the validate log of {config}" in stdout
    assert "Success to compare_cnn_results" in stdout
