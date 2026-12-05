"""End-to-end synthetic WP01 pipeline verification and fail-closed governance tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
SRC_DIR = PROJECT_ROOT / "src"
for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cohort_definition.config import load_phase_03_config
from cohort_definition.pipeline import run_phase_03_pipeline
from dataset_inspection.governance import snapshot_input_checksums, verify_inputs_unmodified
from finalize_phase_03 import main as finalize_main
from prepare_scientific_approval import main as prep_main
from run_phase_04 import main as p4_main
from run_phase_05 import main as p5_main
from run_work_package_01 import main as wp01_main
from verify_work_package_01 import verify_wp01_output_directory

SYNTH_DATA = PROJECT_ROOT / "tests" / "fixtures" / "phase_03_synthetic"


def test_complete_synthetic_wp01_e2e_and_determinism(tmp_path: Path) -> None:
    raw_files = sorted(p for p in SYNTH_DATA.rglob("*") if p.is_file())
    before = snapshot_input_checksums(raw_files)

    p3_dir = tmp_path / "phase03"
    run_phase_03_pipeline(
        load_phase_03_config(
            PROJECT_ROOT / "configs" / "phase_03_synthetic.yaml",
            overrides={"output_dir": str(p3_dir), "generate_figures": False},
        )
    )

    out1 = tmp_path / "wp01_run1"
    out2 = tmp_path / "wp01_run2"
    for out_dir in (out1, out2):
        rc1 = prep_main([
            "--data-dir", str(SYNTH_DATA),
            "--phase03-dir", str(p3_dir),
            "--output-dir", str(out_dir),
            "--data-mode", "synthetic",
        ])
        assert rc1 == 0
        rc2 = finalize_main([
            "--data-dir", str(SYNTH_DATA),
            "--phase03-dir", str(p3_dir),
            "--output-dir", str(out_dir),
            "--data-mode", "synthetic",
            "--synthetic-test-approval",
        ])
        assert rc2 == 0
        rc3 = wp01_main([
            "--data-dir", str(SYNTH_DATA),
            "--phase03-dir", str(p3_dir),
            "--output-dir", str(out_dir),
            "--phase04-config", str(PROJECT_ROOT / "configs" / "phase_04_synthetic.yaml"),
            "--phase05-config", str(PROJECT_ROOT / "configs" / "phase_05_synthetic.yaml"),
        ])
        assert rc3 == 0

        ver = verify_wp01_output_directory(out_dir, check_figures=True, expected_data_mode="synthetic")
        assert ver["passed"] is True, f"Verification errors: {ver['errors']}"

    # Verify deterministic outputs across independent runs
    for rel in (
        "phase_04/feature_type_register.csv",
        "phase_05/descriptive_statistics.csv",
        "phase_05/univariate_analysis.csv",
        "phase_05/tables/table_01_cohort_and_validation_overview.csv",
        "phase_05/tables/table_04_exploratory_statistical_results.csv",
    ):
        assert (out1 / rel).read_bytes() == (out2 / rel).read_bytes()

    # Check WP02 experiment registry configuration
    reg = yaml.safe_load((out1 / "baseline_experiment_registry.yaml").read_text(encoding="utf-8"))
    assert reg["holdout_policy"]["holdout_access_allowed_in_wp02"] is False
    assert set(reg["experiment_01_baseline_comparison"]["algorithms"]) >= {
        "naive_bayes",
        "logistic_regression",
        "random_forest",
        "xgboost",
        "lightgbm",
        "prevalence_baseline",
    }

    # Check raw input immutability
    after = snapshot_input_checksums(raw_files)
    assert verify_inputs_unmodified(before, after)["inputs_unmodified"] is True


def test_restricted_governance_aborts_unsafe_paths(tmp_path: Path) -> None:
    p3_dir = tmp_path / "phase03"
    # 1. Placeholder config paths abort in restricted_local mode
    assert p4_main(["--config", str(PROJECT_ROOT / "configs" / "phase_04.yaml")]) == 2
    assert p5_main(["--config", str(PROJECT_ROOT / "configs" / "phase_05.yaml")]) == 2

    # 2. Workspace path rejected in restricted_local mode
    assert (
        prep_main([
            "--data-dir", str(SYNTH_DATA),
            "--phase03-dir", str(p3_dir),
            "--output-dir", str(PROJECT_ROOT / "results" / "forbidden_restricted_out"),
            "--data-mode", "restricted_local",
        ])
        == 2
    )

    # 3. Cloud-synced path rejected in restricted_local mode
    assert (
        prep_main([
            "--data-dir", str(tmp_path / "OneDrive" / "data"),
            "--phase03-dir", str(p3_dir),
            "--output-dir", str(tmp_path / "out"),
            "--data-mode", "restricted_local",
        ])
        == 2
    )
