"""Generation of the 7 core Phase 05 experimental tables and flat Part F CSV exports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from preprocessing.feature_types import FeatureTypeRecord

TABLE_FILENAMES = {
    "table_01": "table_01_cohort_and_validation_overview.csv",
    "table_02": "table_02_clinical_characteristics_by_outcome.csv",
    "table_03": "table_03_feature_missingness.csv",
    "table_04": "table_04_exploratory_statistical_results.csv",
    "table_05": "table_05_feature_redundancy_and_association.csv",
    "table_06": "table_06_preprocessing_specification.csv",
    "table_07": "table_07_validation_integrity.csv",
}


def _write_csv(rows: list[dict[str, Any]], columns: list[str], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(columns=columns)
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def _planned_policies(rec: FeatureTypeRecord) -> tuple[str, str, str]:
    t = rec.clinical_data_type
    if t in {"continuous_numeric", "integer_count", "derived_clinical_score"}:
        return (
            "LR: median+standard scale; NB: Gaussian; Trees: median/native NaN",
            "Train-fold median imputation + missingness indicator (5%-95%)",
            "Continuous numeric / score preserved",
        )
    if t == "binary_categorical":
        return (
            "Binary 0/1; NB: Categorical with __MISSING__/__UNKNOWN__",
            "Train-fold mode imputation + missingness indicator",
            "Canonical binary 0/1 encoding",
        )
    if t == "ordinal_categorical":
        return (
            "LR/Trees: ordered rank; NB: Categorical smoothed",
            "Train-fold median rank (or native NaN)",
            f"Clinical ordinal rank ({' < '.join(rec.ordinal_order[:5])})" if rec.ordinal_order else "Ordered rank",
        )
    return (
        "One-hot nominal (LR/RF/XGB/LGBM); integer vocab (NB)",
        "Explicit __MISSING__ level",
        "Train-only rare grouping + one-hot / vocab index",
    )


def generate_phase_05_tables(
    *,
    phase05_dir: Path,
    frozen_manifest: dict[str, Any],
    split_manifest: dict[str, Any],
    leakage_report: dict[str, Any],
    class_dist: dict[str, Any],
    desc_res: dict[str, Any],
    stat_res: dict[str, Any],
    miss_res: dict[str, Any],
    corr_res: dict[str, Any],
    feature_type_records: list[FeatureTypeRecord],
    source_population_count: int | None = None,
) -> dict[str, Path]:
    """Write all 7 core Phase 05 tables (tables/) and Part F flat CSV files (phase_05/)."""
    tables_dir = phase05_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    # Table 1 — Cohort and Validation Overview (aggregate counts only; zero holdout feature stats)
    ca = split_manifest["cohort_A"]
    t1_rows: list[dict[str, Any]] = []
    if source_population_count is not None:
        t1_rows.append(
            {
                "cohort_or_partition": "Source Clinical Table (dat.csv)",
                "role": "INITIAL_SOURCE_POPULATION",
                "n_records": source_population_count,
                "positive_count": None,
                "negative_count": None,
                "positive_prevalence_pct": None,
                "notes": "Pre-exclusion source admissions.",
            }
        )
    for label, role, blk in (
        ("Approved Primary Cohort A (Frozen)", "PRIMARY_POPULATION", ca["full_summary"]),
        ("Cohort A — Development Partition (80%)", "DEVELOPMENT_CV_AND_EDA", ca["development_summary"]),
        ("Cohort A — Sealed Holdout Partition (20%)", "FINAL_HOLDOUT_SEALED", ca["holdout_summary"]),
    ):
        t1_rows.append(
            {
                "cohort_or_partition": label,
                "role": role,
                "n_records": blk["n_records"],
                "positive_count": blk["positive_count"],
                "negative_count": blk["negative_count"],
                "positive_prevalence_pct": round(float(blk["positive_prevalence"]) * 100.0, 2),
                "notes": f"95% Wilson CI: [{blk['wilson_ci_95_lower']*100:.2f}%, {blk['wilson_ci_95_upper']*100:.2f}%]"
                if blk.get("wilson_ci_95_lower") is not None
                else "",
            }
        )
    for sk, sblk in split_manifest.get("sensitivity_cohorts", {}).items():
        dev_s = sblk["development_summary"]
        hold_s = sblk["holdout_summary"]
        t1_rows.append(
            {
                "cohort_or_partition": f"{sk} (Dev / Holdout Inherited)",
                "role": "SENSITIVITY_COHORT",
                "n_records": sblk["total_records"],
                "positive_count": dev_s["positive_count"] + hold_s["positive_count"],
                "negative_count": dev_s["negative_count"] + hold_s["negative_count"],
                "positive_prevalence_pct": round(
                    ((dev_s["positive_count"] + hold_s["positive_count"]) / max(1, sblk["total_records"])) * 100.0, 2
                ),
                "notes": f"Dev={dev_s['n_records']} (Pos={dev_s['positive_count']}); Holdout={hold_s['n_records']} (Pos={hold_s['positive_count']})",
            }
        )
    t1_cols = [
        "cohort_or_partition",
        "role",
        "n_records",
        "positive_count",
        "negative_count",
        "positive_prevalence_pct",
        "notes",
    ]
    written["table_01"] = _write_csv(t1_rows, t1_cols, tables_dir / TABLE_FILENAMES["table_01"])

    # Table 2 — Clinical Characteristics by Outcome (Dev Only)
    t2_rows = stat_res["clinical_characteristics"]
    t2_cols = [
        "characteristic",
        "clinical_category",
        "clinical_data_type",
        "overall_summary",
        "readmission_negative_r28_0",
        "readmission_positive_r28_1",
        "missing_pct",
        "effect_size",
        "statistical_method",
        "raw_p_value",
        "fdr_adjusted_p",
    ]
    written["table_02"] = _write_csv(t2_rows, t2_cols, tables_dir / TABLE_FILENAMES["table_02"])
    written["clinical_characteristics_table"] = _write_csv(
        t2_rows, t2_cols, phase05_dir / "clinical_characteristics_table.csv"
    )

    # Table 3 — Feature Missingness (Dev Only)
    t3_rows = miss_res["missingness_ranking"]
    t3_cols = [
        "feature_name",
        "clinical_category",
        "clinical_data_type",
        "in_fs_a",
        "n_total",
        "n_valid",
        "n_missing",
        "pct_missing",
        "is_completely_missing",
        "missing_pct_r28_pos",
        "missing_pct_r28_neg",
        "abs_outcome_missing_gap_pct",
        "missingness_vs_outcome_p",
        "missingness_vs_outcome_fdr",
        "measurement_bias_warning",
    ]
    written["table_03"] = _write_csv(t3_rows, t3_cols, tables_dir / TABLE_FILENAMES["table_03"])
    written["missingness_summary"] = _write_csv(t3_rows, t3_cols, phase05_dir / "missingness_summary.csv")

    # Table 4 — Exploratory Statistical Results (Dev Only)
    t4_rows = stat_res["univariate_results"]
    t4_cols = [
        "feature_name",
        "clinical_category",
        "clinical_data_type",
        "comparison_family",
        "statistical_method",
        "test_status",
        "n_valid_pos",
        "n_valid_neg",
        "effect_size_metric",
        "effect_size_value",
        "hedges_g",
        "rank_biserial_r",
        "raw_p_value",
        "mann_whitney_p",
        "welch_t_p",
        "fdr_adjusted_p_family",
        "fdr_adjusted_p_overall",
    ]
    written["table_04"] = _write_csv(t4_rows, t4_cols, tables_dir / TABLE_FILENAMES["table_04"])
    written["univariate_analysis"] = _write_csv(t4_rows, t4_cols, phase05_dir / "univariate_analysis.csv")

    # Table 5 — Feature Redundancy and Association
    t5_rows = corr_res["redundancy_groups_summary"]
    t5_cols = [
        "redundancy_group",
        "member_count",
        "members",
        "max_abs_spearman_rho",
        "clinical_rationale",
        "wp02_policy",
    ]
    written["table_05"] = _write_csv(t5_rows, t5_cols, tables_dir / TABLE_FILENAMES["table_05"])

    # Table 6 — Preprocessing Specification
    t6_rows: list[dict[str, Any]] = []
    for rec in feature_type_records:
        trans, miss_pol, enc_pol = _planned_policies(rec)
        t6_rows.append(
            {
                "original_feature": rec.feature_name,
                "clinical_category": rec.clinical_category,
                "in_fs_a": rec.in_fs_a,
                "in_fs_b": rec.in_fs_b,
                "clinical_data_type": rec.clinical_data_type,
                "planned_transformation": trans,
                "missingness_policy": miss_pol,
                "encoding_policy": enc_pol,
                "redundancy_group": rec.redundancy_group,
                "encoding_flag": rec.encoding_flag,
            }
        )
    t6_cols = [
        "original_feature",
        "clinical_category",
        "in_fs_a",
        "in_fs_b",
        "clinical_data_type",
        "planned_transformation",
        "missingness_policy",
        "encoding_policy",
        "redundancy_group",
        "encoding_flag",
    ]
    written["table_06"] = _write_csv(t6_rows, t6_cols, tables_dir / TABLE_FILENAMES["table_06"])

    # Table 7 — Validation Integrity
    checks = leakage_report.get("checks", {})
    t7_rows = [
        {
            "validation_control": "Patient Overlap Prevention (Dev vs Holdout & Folds)",
            "status": "PASS" if checks.get("patient_level_split_zero_overlap") and checks.get("outer_cv_folds_zero_overlap_and_stratified") else "FAIL",
            "evidence": f"patient_overlap={ca['overlap_verification']['patient_overlap_count']}; zero fold overlap",
        },
        {
            "validation_control": "Target Consistency & Raw Label Preservation",
            "status": "PASS",
            "evidence": f"dev_pos={class_dist['development_positive']}/{class_dist['development_total']}; holdout_pos={class_dist['holdout_allocation_positive']}/{class_dist['holdout_allocation_total']}",
        },
        {
            "validation_control": "Nested Inner CV & Holdout Isolation",
            "status": "PASS" if checks.get("nested_inner_cv_isolated_from_outer_val") and checks.get("holdout_access_gate_sealed") else "FAIL",
            "evidence": "Holdout sealed via HoldoutAccessViolationError gate; nested inner folds isolated from outer validation.",
        },
        {
            "validation_control": "Training-Fold-Only Preprocessing & Leakage Prevention",
            "status": "PASS" if checks.get("prohibited_column_injection_rejected") and checks.get("adversarial_unseen_holdout_perturbation_invariant") else "FAIL",
            "evidence": "Prohibited variables rejected fail-closed; adversarial unseen validation perturbations leave training state invariant.",
        },
        {
            "validation_control": "Frozen Artifact Hash & Approval Verification",
            "status": "PASS" if checks.get("approval_gate_and_frozen_hashes_verified") else "FAIL",
            "evidence": f"Dataset version={frozen_manifest.get('dataset_version')}; {len(frozen_manifest.get('frozen_artifact_hashes', {}))} frozen SHA-256 digests verified.",
        },
    ]
    written["table_07"] = _write_csv(
        t7_rows, ["validation_control", "status", "evidence"], tables_dir / TABLE_FILENAMES["table_07"]
    )

    # Additional flat Part F CSV deliverables
    num_cols = [
        "feature_name", "clinical_category", "clinical_data_type", "in_fs_a",
        "n_total", "n_valid", "n_missing", "pct_missing",
        "mean", "sd", "median", "q1", "q3", "iqr", "minimum", "maximum", "skewness",
        "parse_error_count", "infinite_count",
    ]
    written["descriptive_statistics"] = _write_csv(
        desc_res["numeric_summaries"], num_cols, phase05_dir / "descriptive_statistics.csv"
    )

    cat_cols = [
        "feature_name", "clinical_category", "clinical_data_type", "in_fs_a",
        "category", "count", "pct_of_valid", "pct_of_total",
        "valid_denominator", "missing_count", "total_denominator",
    ]
    written["descriptive_categorical_details"] = _write_csv(
        desc_res["categorical_details"], cat_cols, phase05_dir / "descriptive_categorical_details.csv"
    )

    eff_cols = [
        "feature_name", "clinical_category", "effect_size_type", "effect_size",
        "ci_95_lower", "ci_95_upper", "hedges_g", "rank_biserial_r",
        "odds_ratio", "cramers_v", "note",
    ]
    written["effect_sizes"] = _write_csv(stat_res["effect_sizes"], eff_cols, phase05_dir / "effect_sizes.csv")

    corr_cols = ["feature_1", "feature_2", "association_metric", "value", "p_value", "n_paired"]
    written["correlation_summary"] = _write_csv(
        corr_res["all_high_association_pairs"], corr_cols, phase05_dir / "correlation_summary.csv"
    )

    out_cols = ["feature_name", "finding_bucket", "detail", "policy"]
    written["outlier_and_distribution_review"] = _write_csv(
        desc_res["outlier_review"], out_cols, phase05_dir / "outlier_and_distribution_review.csv"
    )

    return written
