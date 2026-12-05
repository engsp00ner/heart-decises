"""Stage M: Deterministic CSV tables 1 through 11 updated for Phase 03 Corrective Audit."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from cohort_definition.clinical_taxonomy import CLINICAL_CATEGORIES_23
from cohort_definition.feature_eligibility import (
    ADMISSIBLE_STATUSES,
    VALID_ELIGIBILITY_STATUSES,
)
from dataset_inspection.governance import RestrictedSafeLogger

TABLE_FILENAMES = {
    "table_01": "table_01_source_population_characteristics.csv",
    "table_02": "table_02_cohort_inclusion_exclusion_criteria.csv",
    "table_03": "table_03_candidate_cohort_comparison.csv",
    "table_04": "table_04_primary_target_distribution_by_cohort.csv",
    "table_05": "table_05_clinical_feature_category_summary.csv",
    "table_06": "table_06_feature_eligibility_status_summary.csv",
    "table_07": "table_07_excluded_features_and_justifications.csv",
    "table_08": "table_08_timing_and_leakage_review.csv",
    "table_09": "table_09_competing_mortality_and_disposition_summary.csv",
    "table_10": "table_10_candidate_feature_set_definitions.csv",
    "table_11": "table_11_outstanding_uncertainties.csv",
}


def _write_csv(rows: list[dict[str, Any]], columns: list[str], path: Path) -> Path:
    """Write a deterministic UTF-8 CSV table with explicit column ordering."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(columns=columns)
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def generate_phase_03_tables(
    *,
    payload: dict[str, Any],
    tables_dir: Path,
    logger: RestrictedSafeLogger | None = None,
) -> dict[str, Path]:
    """Generate all 11 required descriptive CSV tables in tables_dir."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, Path] = {}

    inventory_rows: list[dict[str, Any]] = payload["inventory_dicts"]
    exclusion_rows: list[dict[str, Any]] = payload["exclusion_log"]
    cohort_comp_rows: list[dict[str, Any]] = payload["cohort_comparison"]
    competing: dict[str, Any] = payload["competing_outcomes"]
    feature_sets: dict[str, Any] = payload["feature_sets"]
    med_report: dict[str, Any] = payload["medication_strategy"]
    source_summary: dict[str, Any] = payload["source_population_summary"]

    # Table 1 — Source Population Characteristics and Dimensions
    t1_rows = list(source_summary.get("table_rows", []))
    t1_cols = [
        "table_name",
        "table_role",
        "row_count",
        "column_count",
        "distinct_patient_ids",
        "missing_patient_ids",
        "duplicate_patient_id_keys",
        "observational_unit",
        "overall_missing_pct",
    ]
    generated["table_01"] = _write_csv(t1_rows, t1_cols, tables_dir / TABLE_FILENAMES["table_01"])

    # Table 2 — Cohort Inclusion and Exclusion Criteria
    t2_cols = [
        "execution_order",
        "rule_id",
        "rule_name",
        "applicable_cohorts",
        "uses_prediction_time_only_info",
        "n_evaluated",
        "n_excluded",
        "n_remaining",
        "excluded_pos_count",
        "excluded_neg_count",
        "excluded_missing_or_invalid_target_count",
        "remaining_pos_count",
        "remaining_neg_count",
        "rule_description",
        "scientific_justification",
    ]
    generated["table_02"] = _write_csv(exclusion_rows, t2_cols, tables_dir / TABLE_FILENAMES["table_02"])

    # Table 3 — Candidate Cohort Comparison
    t3_cols = [
        "cohort_key",
        "cohort_label",
        "role",
        "prediction_time",
        "n_records",
        "n_unique_patients",
        "positive_count",
        "negative_count",
        "positive_prevalence",
        "wilson_ci_95_lower",
        "wilson_ci_95_upper",
        "routine_alive_count",
        "in_hospital_death_count",
        "dama_count",
        "documented_transfer_count",
        "unknown_or_other_disposition_count",
        "fs_a_predictor_count",
        "fs_b_predictor_count",
        "estimand",
        "selection_bias_assessment",
        "generalization_implications",
        "frozen_status",
    ]
    generated["table_03"] = _write_csv(cohort_comp_rows, t3_cols, tables_dir / TABLE_FILENAMES["table_03"])

    # Table 4 — Primary Target Distribution by Cohort
    t4_rows = [
        {
            "cohort_key": c["cohort_key"],
            "cohort_label": c["cohort_label"],
            "target_variable": payload["endpoint_specification"]["target_variable"],
            "n_total": c["n_records"],
            "positive_count": c["positive_count"],
            "negative_count": c["negative_count"],
            "positive_prevalence_pct": round(float(c["positive_prevalence"]) * 100.0, 4),
            "wilson_ci_95_lower_pct": round(float(c["wilson_ci_95_lower"]) * 100.0, 4)
            if c["wilson_ci_95_lower"] is not None
            else None,
            "wilson_ci_95_upper_pct": round(float(c["wilson_ci_95_upper"]) * 100.0, 4)
            if c["wilson_ci_95_upper"] is not None
            else None,
            "in_hospital_deaths_retained": c["in_hospital_death_count"],
        }
        for c in cohort_comp_rows
    ]
    t4_cols = [
        "cohort_key",
        "cohort_label",
        "target_variable",
        "n_total",
        "positive_count",
        "negative_count",
        "positive_prevalence_pct",
        "wilson_ci_95_lower_pct",
        "wilson_ci_95_upper_pct",
        "in_hospital_deaths_retained",
    ]
    generated["table_04"] = _write_csv(t4_rows, t4_cols, tables_dir / TABLE_FILENAMES["table_04"])

    # Table 5 — Clinical Feature Category Summary (23 categories)
    t5_rows = []
    for cat in CLINICAL_CATEGORIES_23:
        cat_vars = [r for r in inventory_rows if r["clinical_category"] == cat]
        t5_rows.append(
            {
                "clinical_category": cat,
                "total_variables": len(cat_vars),
                "eligible_confirmed_count": sum(
                    1 for r in cat_vars if r["final_eligibility_recommendation"] == "ELIGIBLE_CONFIRMED"
                ),
                "eligible_conditional_count": sum(
                    1 for r in cat_vars if r["final_eligibility_recommendation"] == "ELIGIBLE_CONDITIONAL"
                ),
                "excluded_count": sum(
                    1 for r in cat_vars if r["final_eligibility_recommendation"].startswith("EXCLUDED_")
                ),
                "hold_count": sum(
                    1 for r in cat_vars if r["final_eligibility_recommendation"].startswith("HOLD_")
                ),
            }
        )
    t5_cols = [
        "clinical_category",
        "total_variables",
        "eligible_confirmed_count",
        "eligible_conditional_count",
        "excluded_count",
        "hold_count",
    ]
    generated["table_05"] = _write_csv(t5_rows, t5_cols, tables_dir / TABLE_FILENAMES["table_05"])

    # Table 6 — Feature Eligibility Status Summary (10 statuses)
    status_counts = Counter(r["final_eligibility_recommendation"] for r in inventory_rows)
    total_vars = max(1, len(inventory_rows))
    t6_rows = [
        {
            "eligibility_status": st,
            "variable_count": status_counts.get(st, 0),
            "percentage_of_total": round(status_counts.get(st, 0) / total_vars * 100.0, 2),
            "admitted_to_fs_a": sum(
                1
                for r in inventory_rows
                if r["final_eligibility_recommendation"] == st
                and r["feature_set_assignment"] == "FS_A_AND_FS_B"
            ),
            "admitted_to_fs_b": sum(
                1
                for r in inventory_rows
                if r["final_eligibility_recommendation"] == st
                and r["feature_set_assignment"] in {"FS_A_AND_FS_B", "FS_B_ADMISSION_DAY_MAIN"}
            ),
            "conditional_fs_c_held": sum(
                1
                for r in inventory_rows
                if r["final_eligibility_recommendation"] == st
                and r["feature_set_assignment"] == "FS_C_CONDITIONAL_SENSITIVITY_HELD"
            ),
        }
        for st in VALID_ELIGIBILITY_STATUSES
    ]
    t6_cols = [
        "eligibility_status",
        "variable_count",
        "percentage_of_total",
        "admitted_to_fs_a",
        "admitted_to_fs_b",
        "conditional_fs_c_held",
    ]
    generated["table_06"] = _write_csv(t6_rows, t6_cols, tables_dir / TABLE_FILENAMES["table_06"])

    # Table 7 — Excluded Features and Scientific Justifications
    t7_rows = [
        r
        for r in inventory_rows
        if r["final_eligibility_recommendation"].startswith("EXCLUDED_")
    ]
    t7_cols = [
        "original_column_name",
        "normalized_internal_name",
        "clinical_category",
        "publication_timing_window",
        "final_eligibility_recommendation",
        "earliest_supported_availability",
        "potential_leakage_mechanism",
        "evidence_source",
        "inclusion_or_exclusion_rationale",
    ]
    generated["table_07"] = _write_csv(t7_rows, t7_cols, tables_dir / TABLE_FILENAMES["table_07"])

    # Table 8 — Timing and Leakage Review (separating Phase 02 preliminary vs Step 03 final)
    t8_cols = [
        "original_column_name",
        "clinical_category",
        "documented_measurement_time",
        "publication_timing_window",
        "earliest_supported_availability",
        "information_availability_at_prediction_time",
        "phase_02_preliminary_discharge_diagnostic",
        "step_03_prediction_setting",
        "final_eligibility_recommendation",
        "evidence_source",
        "evidence_confidence",
        "feature_set_assignment",
        "potential_leakage_mechanism",
    ]
    generated["table_08"] = _write_csv(inventory_rows, t8_cols, tables_dir / TABLE_FILENAMES["table_08"])

    # Table 9 — Competing Mortality and Reconciled Disposition Summary
    t9_rows = list(competing.get("disposition_summary", []))
    t9_cols = [
        "disposition_group",
        "initial_total_count",
        "cohort_A_retained_count",
        "cohort_A_r28_positive",
        "cohort_A_r28_negative",
        "initial_r28_missing_or_invalid",
    ]
    generated["table_09"] = _write_csv(t9_rows, t9_cols, tables_dir / TABLE_FILENAMES["table_09"])

    # Table 10 — Candidate Feature Set Definitions (FS-A, FS-B, FS-C, FS-M)
    t10_rows = [
        {
            "feature_set_id": feature_sets["FS_A"]["feature_set_id"],
            "name": feature_sets["FS_A"]["name"],
            "proposed_role": feature_sets["FS_A"]["proposed_role"],
            "prediction_setting": feature_sets["FS_A"]["prediction_setting"],
            "ready_for_actual_modeling": feature_sets["FS_A"]["ready_for_actual_modeling"],
            "scientific_approval_status": feature_sets["FS_A"]["scientific_approval_status"],
            "predictor_count": feature_sets["FS_A"]["predictor_count"],
            "notes": feature_sets["FS_A"]["notes"],
        },
        {
            "feature_set_id": feature_sets["FS_B"]["feature_set_id"],
            "name": feature_sets["FS_B"]["name"],
            "proposed_role": feature_sets["FS_B"]["proposed_role"],
            "prediction_setting": feature_sets["FS_B"]["prediction_setting"],
            "ready_for_actual_modeling": feature_sets["FS_B"]["ready_for_actual_modeling"],
            "scientific_approval_status": feature_sets["FS_B"]["scientific_approval_status"],
            "predictor_count": feature_sets["FS_B"]["predictor_count"],
            "notes": feature_sets["FS_B"]["scientific_condition"],
        },
        {
            "feature_set_id": feature_sets["FS_C"]["feature_set_id"],
            "name": feature_sets["FS_C"]["name"],
            "proposed_role": feature_sets["FS_C"]["proposed_role"],
            "prediction_setting": feature_sets["FS_C"]["prediction_setting"],
            "ready_for_actual_modeling": feature_sets["FS_C"]["ready_for_actual_modeling"],
            "scientific_approval_status": feature_sets["FS_C"]["scientific_approval_status"],
            "predictor_count": feature_sets["FS_C"]["conditional_held_candidate_count"],
            "notes": feature_sets["FS_C"]["rationale"],
        },
        {
            "feature_set_id": feature_sets["FS_M"]["feature_set_id"],
            "name": feature_sets["FS_M"]["name"],
            "proposed_role": feature_sets["FS_M"]["proposed_role"],
            "prediction_setting": feature_sets["FS_M"]["prediction_setting"],
            "ready_for_actual_modeling": feature_sets["FS_M"]["ready_for_actual_modeling"],
            "scientific_approval_status": feature_sets["FS_M"]["scientific_approval_status"],
            "predictor_count": feature_sets["FS_M"]["medication_predictor_count"],
            "notes": feature_sets["FS_M"]["rationale"],
        },
    ]
    t10_cols = [
        "feature_set_id",
        "name",
        "proposed_role",
        "prediction_setting",
        "ready_for_actual_modeling",
        "scientific_approval_status",
        "predictor_count",
        "notes",
    ]
    generated["table_10"] = _write_csv(t10_rows, t10_cols, tables_dir / TABLE_FILENAMES["table_10"])

    # Table 11 — Outstanding Clinical and Methodological Uncertainties
    feas = competing["competing_risk_survival_feasibility"]
    mort_rec = payload["disposition_reconciliation"]["cohort_A"]["mortality_reconciliation"]
    t11_rows = [
        {
            "uncertainty_id": "RD-01",
            "domain": "Prediction Setting",
            "status": "PENDING_RESEARCHER_APPROVAL",
            "description": "Confirm Admission-Day Baseline Assessment Prediction (FS-B main candidate, FS-A minimal baseline comparison) as retrospective baseline prognostic setting.",
            "recommended_resolution": "Approve FS-B as main retrospective setting with FS-A baseline comparison; explicitly disclaim real-time hour-zero deployment.",
        },
        {
            "uncertainty_id": "RD-02",
            "domain": "Primary Endpoint Origin",
            "status": "PENDING_RESEARCHER_APPROVAL",
            "description": f"Empirical origin diagnostic: {payload['endpoint_specification']['follow_up_origin_empirical_diagnostic']}.",
            "recommended_resolution": "Preserve binary label unaltered as 'dataset-defined 28-day readmission outcome' and review local temporal counts.",
        },
        {
            "uncertainty_id": "RD-03",
            "domain": "Primary Cohort & Reconciled Dispositions",
            "status": "PENDING_RESEARCHER_APPROVAL",
            "description": f"Discordant mortality records in Cohort A: {mort_rec['total_discordant_mortality_records']}. Separate EX-08A/08B and EX-10A/10B.",
            "recommended_resolution": "Adopt Cohort A as primary; retain reconciled Cohorts B and C strictly as sensitivity cohorts.",
        },
        {
            "uncertainty_id": "RD-04",
            "domain": "Competing Mortality & Survival Feasibility",
            "status": feas["feasibility_verdict"],
            "description": "Missing last-known censoring dates, unverified origin, and missing/ambiguous event times preclude unassumed Fine-Gray/CSH modeling.",
            "recommended_resolution": "Retain observed-event binary readmission estimand in Cohort A alongside Cohort B sensitivity.",
        },
        {
            "uncertainty_id": "RD-05",
            "domain": "Held Inpatient & Conditional Features (FS-C)",
            "status": "PENDING_CLINICAL_APPROVAL",
            "description": f"{status_counts.get('HOLD_TIMING_VERIFICATION', 0)} timing-held and {status_counts.get('HOLD_CLINICAL_VERIFICATION', 0)} clinical-held variables (e.g., LVEF, acute.renal.failure, oxygen.inhalation, visit.times).",
            "recommended_resolution": "Keep excluded from primary matrix unless timing is verified; review feature_eligibility_register.csv.",
        },
        {
            "uncertainty_id": "RD-06",
            "domain": "Medication Table (FS-M / dat_md.csv)",
            "status": med_report.get("fs_c_status", "UNAVAILABLE"),
            "description": "1:N inpatient medication table lacks verified pre-admission order timestamps.",
            "recommended_resolution": "Keep FS-M separately deferred; do not perform 1:N join onto dat.csv.",
        },
    ]
    t11_cols = [
        "uncertainty_id",
        "domain",
        "status",
        "description",
        "recommended_resolution",
    ]
    generated["table_11"] = _write_csv(t11_rows, t11_cols, tables_dir / TABLE_FILENAMES["table_11"])

    if logger is not None:
        logger.info("STAGE", f"Stage M tables generated: {len(generated)} CSV tables in {tables_dir.name}.")
    return generated
