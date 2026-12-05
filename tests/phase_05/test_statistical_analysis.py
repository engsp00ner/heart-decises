"""Tests for Phase 05 statistical tests, effect sizes, BH-FDR correction, and holdout isolation."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from cohort_definition.approval import finalize_scientific_approval_and_freeze, prepare_scientific_approval_package
from cohort_definition.config import Phase03GovernanceConfig, load_phase_03_config
from cohort_definition.pipeline import run_phase_03_pipeline
from exploratory_analysis.config import load_phase_05_config
from exploratory_analysis.effect_sizes import (
    compute_cramers_v,
    compute_hedges_g,
    compute_odds_ratio_2x2,
    compute_rank_biserial_correlation,
)
from exploratory_analysis.pipeline import run_phase_05_pipeline
from exploratory_analysis.statistical_tests import run_outcome_group_comparisons
from preprocessing.config import load_phase_04_config
from preprocessing.feature_types import FeatureTypeRecord
from preprocessing.pipeline import run_phase_04_pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SYNTH_DATA = PROJECT_ROOT / "tests" / "fixtures" / "phase_03_synthetic"


def _synthetic_governance() -> Phase03GovernanceConfig:
    return Phase03GovernanceConfig(
        data_mode="synthetic",
        quiet_console=True,
        allow_raw_value_logging=False,
        require_input_immutability_check=True,
        fail_closed_isolation=False,
        reject_cloud_sync_paths=False,
        allow_workspace_override=True,
    )


def test_sparse_categorical_and_effect_sizes_and_fdr() -> None:
    or_sparse = compute_odds_ratio_2x2(0, 10, 5, 25)
    assert or_sparse["continuity_correction_applied"] is True
    assert or_sparse["odds_ratio"] is not None and or_sparse["odds_ratio"] > 0

    pos = np.array([10.0, 12.0, 14.0, 16.0])
    neg = np.array([2.0, 4.0, 6.0, 8.0])
    hg = compute_hedges_g(pos, neg)
    rb = compute_rank_biserial_correlation(pos, neg)
    assert hg["hedges_g"] is not None and hg["hedges_g"] > 0
    assert rb == 1.0

    v = compute_cramers_v(np.array([[10, 0], [0, 10]]))
    assert v == 1.0

    # Sparse R x 2 categorical + continuous + degenerate constant column
    df = pd.DataFrame(
        {
            "biomarker": [str(x) for x in [10, 12, 14, 16, 18, 2, 3, 4, 5, 6, 7, 8]],
            "sparse_ward": ["A", "B", "C", "A", "A", "A", "B", "B", "C", "C", "D", "D"],
            "binary_rare": ["1", "0", "0", "0", "0", "0", "0", "0", "0", "0", "0", "0"],
            "const_col": ["1"] * 12,
        }
    )
    y = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=int)
    recs = [
        FeatureTypeRecord("biomarker", "biomarker", "Cardiac", False, True, "continuous_numeric", "", (), "NONE", "", "VERIFIED", 12, 12),
        FeatureTypeRecord("sparse_ward", "sparse_ward", "Hospital", True, True, "nominal_categorical", "", (), "NONE", "", "VERIFIED", 12, 4),
        FeatureTypeRecord("binary_rare", "binary_rare", "Comorb", True, True, "binary_categorical", "", (), "NONE", "", "VERIFIED", 12, 2),
        FeatureTypeRecord("const_col", "const_col", "Comorb", True, True, "binary_categorical", "", (), "NONE", "", "VERIFIED", 12, 1),
    ]
    res = run_outcome_group_comparisons(df, y, recs, ("", "na"))
    rows = {r["feature_name"]: r for r in res["univariate_results"]}

    assert rows["const_col"]["test_status"] == "SKIPPED_DEGENERATE"
    assert rows["const_col"]["raw_p_value"] is None
    assert "permutation" in rows["sparse_ward"]["statistical_method"].lower()
    assert rows["binary_rare"]["statistical_method"] == "Fisher's exact test"

    tested_p = [r["raw_p_value"] for r in res["univariate_results"] if r["raw_p_value"] is not None]
    _, expected_q, _, _ = multipletests(tested_p, method="fdr_bh")
    observed_q = [r["fdr_adjusted_p_overall"] for r in res["univariate_results"] if r["raw_p_value"] is not None]
    assert np.allclose(observed_q, np.round(expected_q, 6), atol=1e-5)


def test_adversarial_holdout_mutation_produces_identical_phase05_tables(tmp_path: Path) -> None:
    p3_dir = tmp_path / "phase03"
    wp01_clean = tmp_path / "wp01_clean"
    gov = _synthetic_governance()
    run_phase_03_pipeline(
        load_phase_03_config(
            PROJECT_ROOT / "configs" / "phase_03_synthetic.yaml",
            overrides={"output_dir": str(p3_dir), "generate_figures": False},
        )
    )
    prepare_scientific_approval_package(
        data_dir=SYNTH_DATA, phase03_dir=p3_dir, output_dir=wp01_clean, governance=gov, project_root=PROJECT_ROOT
    )
    finalize_scientific_approval_and_freeze(
        data_dir=SYNTH_DATA,
        phase03_dir=p3_dir,
        output_dir=wp01_clean,
        governance=gov,
        project_root=PROJECT_ROOT,
        synthetic_test_approval=True,
    )
    p4_cfg = load_phase_04_config(
        PROJECT_ROOT / "configs" / "phase_04_synthetic.yaml",
        overrides={"output_dir": str(wp01_clean), "wp01_dir": str(wp01_clean)},
    )
    run_phase_04_pipeline(p4_cfg)

    # Copy wp01_clean -> wp01_mutated and corrupt ONLY holdout feature values
    wp01_mut = tmp_path / "wp01_mut"
    shutil.copytree(wp01_clean, wp01_mut)
    hold_path = wp01_mut / "phase_04" / "splits" / "holdout_sealed" / "cohort_A_holdout.csv"
    hold_df = pd.read_csv(hold_path, dtype=str, keep_default_na=False)
    for col in hold_df.columns[2:]:
        hold_df[col] = "999999.0"
    hold_df.to_csv(hold_path, index=False, encoding="utf-8")

    p5_clean = load_phase_05_config(
        PROJECT_ROOT / "configs" / "phase_05_synthetic.yaml",
        overrides={"output_dir": str(wp01_clean), "wp01_dir": str(wp01_clean), "generate_figures": False},
    )
    p5_mut = load_phase_05_config(
        PROJECT_ROOT / "configs" / "phase_05_synthetic.yaml",
        overrides={"output_dir": str(wp01_mut), "wp01_dir": str(wp01_mut), "generate_figures": False},
    )
    run_phase_05_pipeline(p5_clean, source_population_count=150)
    run_phase_05_pipeline(p5_mut, source_population_count=150)

    for fname in (
        "clinical_characteristics_table.csv",
        "descriptive_statistics.csv",
        "univariate_analysis.csv",
        "effect_sizes.csv",
        "missingness_summary.csv",
        "correlation_summary.csv",
    ):
        assert (wp01_clean / "phase_05" / fname).read_bytes() == (
            wp01_mut / "phase_05" / fname
        ).read_bytes()
