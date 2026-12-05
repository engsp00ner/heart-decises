"""Stages C & L: Candidate cohort CSV export (unmodified raw values) and reconciled cohort comparison."""

from __future__ import annotations

from typing import Any

import pandas as pd

from cohort_definition.config import Phase03Config
from cohort_definition.disposition_reconciliation import (
    DEATH_RECONCILED_STATES,
    RECON_ALIVE_OTHER_DEST,
    RECON_ALIVE_UNKNOWN_DEST,
    RECON_DAMA,
    RECON_FACILITY_TRANSFER,
    RECON_ROUTINE_HOME,
    RECON_UNKNOWN_OUTCOME,
)
from cohort_definition.feature_eligibility import (
    ELIGIBLE_CONFIRMED,
    ClinicalFeatureInventoryRecord,
)
from cohort_definition.leakage_firewall import (
    enforce_approved_modeling_feature_set,
    enforce_predictor_allowlist,
)
from dataset_inspection.inventory import LoadedTable
from dataset_inspection.outcomes import wilson_score_interval


def extract_modeling_views(
    cohort_df: pd.DataFrame,
    allowlist: list[str],
    inventory_lookup: dict[str, ClinicalFeatureInventoryRecord],
    patient_id_col: str,
    target_col: str,
    *,
    allowed_statuses: set[str] | None = None,
    feature_set_spec: dict[str, Any] | None = None,
    require_scientific_approval: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Separate identifiers, leakage-verified predictors, and unmodified target series."""
    if require_scientific_approval:
        if feature_set_spec is None:
            raise ValueError("feature_set_spec is required when require_scientific_approval=True")
        verified_cols = enforce_approved_modeling_feature_set(
            allowlist,
            feature_set_spec,
            inventory_lookup,
            require_scientific_approval=True,
            allow_conditional_features=(
                allowed_statuses is not None and "ELIGIBLE_CONDITIONAL" in allowed_statuses
            ),
        )
    else:
        verified_cols = enforce_predictor_allowlist(
            allowlist,
            allowlist,
            inventory_lookup,
            allowed_statuses=allowed_statuses,
        )

    missing_cols = [c for c in verified_cols if c not in cohort_df.columns]
    if missing_cols:
        raise ValueError(f"Allowlisted columns missing from cohort DataFrame: {missing_cols}")

    identifiers_df = cohort_df[[patient_id_col]].copy()
    x_predictors_df = cohort_df[verified_cols].copy()
    y_target_series = cohort_df[target_col].copy()
    return identifiers_df, x_predictors_df, y_target_series


def build_candidate_cohorts(
    primary_table: LoadedTable,
    exclusion_result: dict[str, Any],
    fs_a_allowlist: list[str],
    fs_b_allowlist: list[str],
    inventory_lookup: dict[str, ClinicalFeatureInventoryRecord],
    config: Phase03Config,
) -> dict[str, Any]:
    """Construct unmodified candidate cohort DataFrames strictly containing FS-B verified predictors."""
    pid_col = config.endpoint.patient_id_column
    target_col = config.endpoint.target_column

    verified_fs_a = enforce_predictor_allowlist(
        fs_a_allowlist, fs_a_allowlist, inventory_lookup, allowed_statuses={ELIGIBLE_CONFIRMED}
    )
    verified_fs_b = enforce_predictor_allowlist(
        fs_b_allowlist, fs_b_allowlist, inventory_lookup, allowed_statuses={ELIGIBLE_CONFIRMED}
    )
    export_predictors = list(dict.fromkeys(verified_fs_a + verified_fs_b))
    enforce_predictor_allowlist(
        export_predictors, export_predictors, inventory_lookup, allowed_statuses={ELIGIBLE_CONFIRMED}
    )

    col_to_internal = {m.original_name: m.internal_name for m in primary_table.column_mappings}
    ordered_orig_cols = [pid_col, target_col] + export_predictors
    internal_cols = [col_to_internal[c] for c in ordered_orig_cols]

    decoded_targets: list[int | None] = exclusion_result["decoded_targets"]
    recon_states: list[str] = exclusion_result["reconciled_states"]
    cohort_indices: dict[str, list[int]] = exclusion_result["cohort_indices"]

    cohort_metadata_specs = {
        "cohort_A": {
            "cohort_label": "Cohort A — Admission-Day Primary Candidate",
            "role": "RECOMMENDED_PRIMARY_CANDIDATE",
            "prediction_time": config.endpoint.proposed_prediction_time,
            "population_definition": (
                "All index-admission HF patients with valid patient ID and valid binary 28-day readmission "
                "outcome (retains in-hospital deaths and non-routine discharges)."
            ),
            "estimand": (
                "Probability of observed dataset-defined 28-day readmission conditional on admission-day baseline "
                "covariates under the dataset's observed competing mortality conditions."
            ),
            "selection_bias_assessment": "Low post-admission selection bias; avoids conditioning on future survival/disposition.",
            "generalization_implications": "Retrospective baseline prognostic model across all eligible HF admissions.",
        },
        "cohort_B": {
            "cohort_label": "Cohort B — Discharge-Alive Sensitivity Cohort",
            "role": "SENSITIVITY_COHORT",
            "prediction_time": "Conditioned on survival to hospital discharge (NOT admission-day baseline)",
            "population_definition": (
                "Subset of Cohort A excluding confirmed in-hospital deaths (EX-08A outcome=='Dead' and EX-08B discordant DestinationDischarge=='Died')."
            ),
            "estimand": (
                "Probability of observed dataset-defined 28-day readmission conditional on surviving hospitalization. "
                "Not labeled as standard 28-day post-discharge prediction unless origin is confirmed."
            ),
            "selection_bias_assessment": "Conditioning on survival to discharge introduces post-admission selection/immortal-time conditioning.",
            "generalization_implications": "Evaluates robustness among hospital survivors; sensitivity check only.",
        },
        "cohort_C": {
            "cohort_label": "Cohort C — Routine-Home-Discharge Sensitivity Cohort",
            "role": "SENSITIVITY_COHORT",
            "prediction_time": "Conditioned on survival and confirmed routine home discharge disposition",
            "population_definition": (
                "Subset of Cohort B excluding DAMA (EX-09), documented HealthcareFacility transfers (EX-10A), and Unknown/Other destinations (EX-10B)."
            ),
            "estimand": "Probability of observed dataset-defined 28-day readmission among routine home discharges.",
            "selection_bias_assessment": "Highest post-admission conditioning; removes DAMA, facility transfers, and unknown destinations.",
            "generalization_implications": "Homogeneity sensitivity analysis only; must not replace Cohort A.",
        },
    }

    cohort_dfs: dict[str, pd.DataFrame] = {}
    cohort_comparison: list[dict[str, Any]] = []

    for c_key in ("cohort_A", "cohort_B", "cohort_C"):
        idxs = cohort_indices[c_key]
        sub_df = primary_table.df.iloc[idxs][internal_cols].copy().reset_index(drop=True)
        sub_df.columns = ordered_orig_cols
        cohort_dfs[c_key] = sub_df

        n_rows = len(idxs)
        n_unique_ids = int(sub_df[pid_col].nunique())
        pos_cnt = sum(1 for i in idxs if decoded_targets[i] == 1)
        neg_cnt = sum(1 for i in idxs if decoded_targets[i] == 0)
        prev = (pos_cnt / n_rows) if n_rows > 0 else 0.0
        ci = wilson_score_interval(pos_cnt, n_rows, config.endpoint.confidence_level)
        ci_low, ci_high = (ci[0], ci[1]) if ci is not None else (None, None)

        inhosp_death_cnt = sum(1 for i in idxs if recon_states[i] in DEATH_RECONCILED_STATES)
        dama_cnt = sum(1 for i in idxs if recon_states[i] == RECON_DAMA)
        transfer_cnt = sum(1 for i in idxs if recon_states[i] == RECON_FACILITY_TRANSFER)
        unknown_dest_cnt = sum(
            1
            for i in idxs
            if recon_states[i] in {RECON_ALIVE_UNKNOWN_DEST, RECON_ALIVE_OTHER_DEST, RECON_UNKNOWN_OUTCOME}
        )
        routine_cnt = sum(1 for i in idxs if recon_states[i] == RECON_ROUTINE_HOME)

        meta = cohort_metadata_specs[c_key]
        cohort_comparison.append(
            {
                "cohort_key": c_key,
                "cohort_label": meta["cohort_label"],
                "role": meta["role"],
                "prediction_time": meta["prediction_time"],
                "population_definition": meta["population_definition"],
                "estimand": meta["estimand"],
                "n_records": n_rows,
                "n_unique_patients": n_unique_ids,
                "positive_count": pos_cnt,
                "negative_count": neg_cnt,
                "positive_prevalence": round(prev, 6),
                "wilson_ci_95_lower": round(ci_low, 6) if ci_low is not None else None,
                "wilson_ci_95_upper": round(ci_high, 6) if ci_high is not None else None,
                "routine_alive_count": routine_cnt,
                "in_hospital_death_count": inhosp_death_cnt,
                "dama_count": dama_cnt,
                "documented_transfer_count": transfer_cnt,
                "unknown_or_other_disposition_count": unknown_dest_cnt,
                "fs_a_predictor_count": len(verified_fs_a),
                "fs_b_predictor_count": len(verified_fs_b),
                "selection_bias_assessment": meta["selection_bias_assessment"],
                "generalization_implications": meta["generalization_implications"],
                "frozen_status": "CANDIDATE_PENDING_RESEARCHER_APPROVAL",
            }
        )

    return {
        "cohort_dataframes": cohort_dfs,
        "cohort_comparison": cohort_comparison,
        "ordered_export_columns": ordered_orig_cols,
        "fs_a_columns": verified_fs_a,
        "fs_b_columns": verified_fs_b,
        "recommended_primary_cohort": "cohort_A",
        "freeze_status": "CANDIDATE_ONLY_NOT_FROZEN_PENDING_HUMAN_APPROVAL",
    }
