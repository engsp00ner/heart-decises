"""Tests for Stage J reports, Tables 1-8, publication figures (PNG >=300 DPI + SVG), and standalone CLI."""

from __future__ import annotations

import struct
import subprocess
import sys
from pathlib import Path

from dataset_inspection.pipeline import run_phase_02_pipeline
from dataset_inspection.reporting import REPORT_FILENAMES
from dataset_inspection.tables import TABLE_FILENAMES

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _read_png_dimensions(png_path: Path) -> tuple[int, int]:
    """Read pixel width and height from PNG IHDR header without extra dependencies."""
    data = png_path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", data[16:24])
    return width, height


def test_end_to_end_reports_tables_and_figures(
    fixtures_root: Path, make_test_config, tmp_path: Path
) -> None:
    """Verify full pipeline produces all 10 reports, 8 tables, and 6 high-res PNG+SVG figures."""
    cfg = make_test_config(fixtures_root / "synthetic_zigong", generate_figures=True)
    res = run_phase_02_pipeline(cfg)

    for fname in REPORT_FILENAMES:
        p = cfg.reports_dir / fname
        assert p.exists(), f"Missing report file: {fname}"
        assert p.stat().st_size > 0

    for fname in TABLE_FILENAMES.values():
        p = cfg.results_dir / "tables" / fname
        assert p.exists(), f"Missing table CSV: {fname}"
        assert p.stat().st_size > 0

    expected_fig_stems = [
        "fig_01_missingness_summary_bar",
        "fig_02_missingness_distribution",
        "fig_03_variable_type_distribution",
        "fig_04_outcome_prevalence",
        "fig_05_clinical_category_distribution",
        "fig_06_data_quality_issue_summary",
    ]
    for stem in expected_fig_stems:
        png = cfg.results_dir / "figures" / f"{stem}.png"
        svg = cfg.results_dir / "figures" / f"{stem}.svg"
        assert png.exists() and png.stat().st_size > 1000
        assert svg.exists() and svg.stat().st_size > 500
        w, h = _read_png_dimensions(png)
        assert w >= 1200 and h >= 900  # At >=300 DPI with >=4x3 inch figure
        svg_text = svg.read_text(encoding="utf-8")
        assert "SYNTHETIC TEST DATA" in svg_text

    # Test standalone report and figure regeneration scripts
    regen_reports = tmp_path / "regen_reports"
    regen_figs = tmp_path / "regen_figs"
    json_path = res["written_reports"]["dataset_inspection.json"]

    r1 = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "generate_phase_02_reports.py"),
            "--inspection-json",
            str(json_path),
            "--output-dir",
            str(regen_reports),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r1.returncode == 0, r1.stderr
    assert (regen_reports / "dataset_validation_report.md").exists()

    r2 = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "generate_phase_02_figures.py"),
            "--inspection-json",
            str(json_path),
            "--output-dir",
            str(regen_figs),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r2.returncode == 0, r2.stderr
    assert (regen_figs / "fig_01_missingness_summary_bar.png").exists()
