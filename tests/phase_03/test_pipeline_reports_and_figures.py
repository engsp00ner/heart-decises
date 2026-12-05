"""End-to-end tests for reports, Tables 1-11, Figures 1-8, determinism, and artifact verifier."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

from cohort_definition.config import load_phase_03_config
from cohort_definition.pipeline import run_phase_03_pipeline
from dataset_inspection.config import compute_file_sha256

SCRIPTS_DIR = Path(__file__).resolve().parent.parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from verify_phase_03_artifacts import EXPECTED_FIGURE_STEMS, verify_output_directory


def test_end_to_end_reports_tables_figures_and_determinism(tmp_path: Path) -> None:
    """Run synthetic pipeline twice and assert all artifacts exist and are byte-deterministic."""
    project_root = Path(__file__).resolve().parent.parent.parent
    cfg_path = project_root / "configs" / "phase_03_synthetic.yaml"

    out_1 = tmp_path / "run_1"
    out_2 = tmp_path / "run_2"
    cfg_1 = load_phase_03_config(cfg_path, overrides={"output_dir": str(out_1), "generate_figures": True})
    cfg_2 = load_phase_03_config(cfg_path, overrides={"output_dir": str(out_2), "generate_figures": True})

    res_1 = run_phase_03_pipeline(cfg_1)
    res_2 = run_phase_03_pipeline(cfg_2)
    assert res_1["integrity_verification"]["overall_integrity_passed"] is True
    assert res_2["integrity_verification"]["overall_integrity_passed"] is True

    # Verify complete artifact suite via standalone script verifier
    v1 = verify_output_directory(out_1, check_figures=True)
    v2 = verify_output_directory(out_2, check_figures=True)
    assert v1["passed"] is True, v1["errors"]
    assert v2["passed"] is True, v2["errors"]

    # Check PNG DPI >= 300 for every figure
    for stem in EXPECTED_FIGURE_STEMS:
        png_path = out_1 / "figures" / f"{stem}.png"
        with Image.open(png_path) as img:
            dpi = img.info.get("dpi", (0, 0))
            assert dpi[0] >= 299 and dpi[1] >= 299, f"Unexpected DPI for {stem}: {dpi}"

    # Verify deterministic SHA-256 across cohorts, feature sets, tables, reports, and figures
    # (ignoring execution_manifest.json which holds execution_timestamp_utc).
    files_1 = sorted(
        (p.relative_to(out_1).as_posix() for p in out_1.rglob("*") if p.is_file() and p.name != "execution_manifest.json")
    )
    files_2 = sorted(
        (p.relative_to(out_2).as_posix() for p in out_2.rglob("*") if p.is_file() and p.name != "execution_manifest.json")
    )
    assert files_1 == files_2

    for rel in files_1:
        h1 = compute_file_sha256(out_1 / rel)
        h2 = compute_file_sha256(out_2 / rel)
        assert h1 == h2, f"Non-deterministic output detected for {rel}"

    # Verify execution manifest records offline safeguards and immutability
    manifest = json.loads((out_1 / "reports" / "execution_manifest.json").read_text(encoding="utf-8"))
    assert manifest["input_immutability_verification"]["inputs_unmodified"] is True
    assert manifest["offline_safeguards"]["external_api_calls"] is False
    assert manifest["offline_safeguards"]["telemetry_enabled"] is False
