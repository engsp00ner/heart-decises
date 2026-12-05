"""Tests for determinism, raw input SHA-256 preservation, privacy safeguards, and offline AST checks."""

from __future__ import annotations

import ast
import io
from contextlib import redirect_stdout
from pathlib import Path

from dataset_inspection.config import compute_file_sha256
from dataset_inspection.governance import sanitize_exception
from dataset_inspection.pipeline import run_phase_02_pipeline
from dataset_inspection.tables import TABLE_FILENAMES

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_deterministic_outputs_and_raw_input_preservation(
    fixtures_root: Path, tmp_path: Path, make_test_config
) -> None:
    """Verify repeated runs produce identical CSVs/JSONs and never alter input checksums."""
    data_dir = fixtures_root / "synthetic_zigong"
    pre_hashes = {
        p.name: compute_file_sha256(p) for p in sorted(data_dir.rglob("*")) if p.is_file()
    }

    cfg1 = make_test_config(data_dir, generate_figures=False)
    cfg1_reports = tmp_path / "run1_reports"
    cfg1_results = tmp_path / "run1_results"
    cfg1 = cfg1.__class__(
        **{**cfg1.__dict__, "reports_dir": cfg1_reports, "results_dir": cfg1_results}
    )

    cfg2_reports = tmp_path / "run2_reports"
    cfg2_results = tmp_path / "run2_results"
    cfg2 = cfg1.__class__(
        **{**cfg1.__dict__, "reports_dir": cfg2_reports, "results_dir": cfg2_results}
    )

    res1 = run_phase_02_pipeline(cfg1)
    res2 = run_phase_02_pipeline(cfg2)

    assert res1["immutability_check"]["inputs_unmodified"] is True
    assert res2["immutability_check"]["inputs_unmodified"] is True

    post_hashes = {
        p.name: compute_file_sha256(p) for p in sorted(data_dir.rglob("*")) if p.is_file()
    }
    assert pre_hashes == post_hashes

    assert (cfg1_reports / "dataset_inspection.json").read_text(encoding="utf-8") == (
        cfg2_reports / "dataset_inspection.json"
    ).read_text(encoding="utf-8")
    assert (cfg1_reports / "dataset_validation_report.md").read_text(encoding="utf-8") == (
        cfg2_reports / "dataset_validation_report.md"
    ).read_text(encoding="utf-8")
    for fname in TABLE_FILENAMES.values():
        assert (cfg1_results / "tables" / fname).read_text(encoding="utf-8") == (
            cfg2_results / "tables" / fname
        ).read_text(encoding="utf-8")


def test_canary_privacy_safeguards_in_restricted_mode(
    fixtures_root: Path, make_test_config
) -> None:
    """Verify canary restricted IDs and clinical strings never echo to stdout, sanitized errors, or outputs."""
    canary_tokens = (
        "CANARY_PATIENT_XYZ_998877",
        "CANARY_SECRET_VAL_445566",
        "CANARY_PATIENT_ABC_112233",
        "CANARY_ERR_778899",
    )

    # Error sanitizer test
    fake_exc = ValueError("Could not parse 'CANARY_SECRET_VAL_445566' for CANARY_PATIENT_XYZ_998877 at row 123456")
    sanitized = sanitize_exception(fake_exc, "Parse test")
    for token in canary_tokens:
        assert token not in sanitized

    # Full restricted_local pipeline run with stdout capture
    cfg = make_test_config(
        fixtures_root / "edge_cases" / "canary_privacy",
        data_mode="restricted_local",
        quiet_console=True,
        generate_figures=True,
    )
    buf = io.StringIO()
    with redirect_stdout(buf):
        run_phase_02_pipeline(cfg)
    stdout_text = buf.getvalue()

    for token in canary_tokens:
        assert token not in stdout_text
        for report_file in cfg.reports_dir.rglob("*"):
            if report_file.is_file():
                assert token not in report_file.read_text(encoding="utf-8")
        for table_file in (cfg.results_dir / "tables").glob("*.csv"):
            assert token not in table_file.read_text(encoding="utf-8")
        for svg_file in (cfg.results_dir / "figures").glob("*.svg"):
            assert token not in svg_file.read_text(encoding="utf-8")


def test_no_network_or_ml_imports_in_package() -> None:
    """Static AST audit proving zero external network, telemetry, or ML/DL library imports."""
    forbidden_modules = {
        "requests",
        "urllib",
        "http",
        "httpx",
        "aiohttp",
        "socket",
        "sklearn",
        "scikit_learn",
        "xgboost",
        "lightgbm",
        "shap",
        "torch",
        "tensorflow",
        "keras",
        "notion",
        "wandb",
        "mlflow",
    }
    pkg_dir = PROJECT_ROOT / "src" / "dataset_inspection"
    for py_file in pkg_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0].lower()
                    assert top not in forbidden_modules, f"Forbidden import {top} in {py_file.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0].lower()
                assert top not in forbidden_modules, f"Forbidden import {top} in {py_file.name}"
