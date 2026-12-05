"""Stages J & K: Revised candidate feature sets (FS-A, FS-B, FS-C, FS-M) with approval gates."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from cohort_definition.feature_eligibility import (
    ADMISSIBLE_STATUSES,
    ELIGIBLE_CONFIRMED,
    ClinicalFeatureInventoryRecord,
)
from cohort_definition.leakage_firewall import enforce_predictor_allowlist


def build_missingness_and_redundancy_policy(
    inventory_records: list[ClinicalFeatureInventoryRecord],
    missingness_result: dict[str, Any],
    quality_result: dict[str, Any],
) -> dict[str, Any]:
    """Build Stage K descriptive policy without executing data-dependent dropping or imputation."""
    inv_by_col = {r.original_column_name: r for r in inventory_records}
    admissible_cols = {
        r.original_column_name
        for r in inventory_records
        if r.final_eligibility_recommendation in ADMISSIBLE_STATUSES
    }

    completely_missing_admissible = [
        r.original_column_name
        for r in inventory_records
        if r.is_completely_missing and r.original_column_name in admissible_cols
    ]
    substantial_missing_admissible = [
        {
            "column_name": r.original_column_name,
            "pct_missing": round(r.pct_missing, 2),
            "eligibility_status": r.final_eligibility_recommendation,
            "feature_set_assignment": r.feature_set_assignment,
        }
        for r in inventory_records
        if r.pct_missing > 20.0 and r.original_column_name in admissible_cols
    ]
    constant_admissible = [
        r.original_column_name
        for r in inventory_records
        if r.is_constant_column and r.original_column_name in admissible_cols
    ]
    unit_unverified_admissible = [
        r.original_column_name
        for r in inventory_records
        if r.clinical_plausibility == "UNIT_UNDOCUMENTED_PLAUSIBILITY_UNVERIFIED"
        and r.original_column_name in admissible_cols
    ]
    mixed_type_admissible = [
        r.original_column_name
        for r in inventory_records
        if r.clinical_plausibility == "MIXED_NUMERIC_UNIT_TEXT_REQUIRES_PARSING"
        and r.original_column_name in admissible_cols
    ]

    group_members: dict[str, list[dict[str, str]]] = defaultdict(list)
    group_notes: dict[str, str] = {}
    for r in inventory_records:
        if r.redundancy_group != "NONE" and r.original_column_name in admissible_cols:
            group_members[r.redundancy_group].append(
                {
                    "column_name": r.original_column_name,
                    "eligibility_status": r.final_eligibility_recommendation,
                    "feature_set_assignment": r.feature_set_assignment,
                }
            )
            group_notes[r.redundancy_group] = r.redundancy_note

    redundancy_groups = [
        {
            "group_id": gid,
            "member_count": len(members),
            "members": members,
            "policy_note": group_notes[gid],
        }
        for gid, members in sorted(group_members.items())
        if len(members) >= 2
    ]

    co_missing_admissible = []
    for cl in missingness_result.get("co_missing_clusters", []):
        shared_adm = [v for v in cl.get("variables", []) if v in admissible_cols]
        if len(shared_adm) >= 2:
            co_missing_admissible.append(
                {
                    "variables": shared_adm,
                    "pct_missing_shared": cl.get("pct_missing_shared"),
                }
            )

    return {
        "policy_principles": [
            "NO full-cohort predictor dropping based solely on missingness %, observed variance, or collinearity in Step 03.",
            "NO imputation, scaling, encoding, or statistical feature selection in Step 03 (all deferred to Step 04 training folds).",
            "Deterministic schema exclusions apply strictly to identifiers, outcomes, structural index columns, and verified temporal leaks.",
            "Clinically related or deterministically derived score groups are flagged for Step 04 modeling comparisons without premature removal.",
        ],
        "completely_missing_admissible_columns": completely_missing_admissible,
        "substantial_missing_admissible_columns": substantial_missing_admissible,
        "constant_admissible_columns": constant_admissible,
        "unit_unverified_admissible_columns": unit_unverified_admissible,
        "mixed_type_parsing_required": mixed_type_admissible,
        "co_missing_admissible_clusters": co_missing_admissible,
        "derived_and_related_redundancy_groups": redundancy_groups,
        "n_admissible_with_inventory_match": len(admissible_cols & set(inv_by_col)),
        "quality_issues_total": len(quality_result.get("quality_issues", [])),
    }


def build_candidate_feature_sets(
    inventory_records: list[ClinicalFeatureInventoryRecord],
    medication_report: dict[str, Any],
    missingness_result: dict[str, Any],
    quality_result: dict[str, Any],
) -> dict[str, Any]:
    """Build FS-A, FS-B, FS-C, and FS-M candidate specifications marked pending researcher approval."""
    inv_lookup = {r.original_column_name: r for r in inventory_records}
    stage_k_policy = build_missingness_and_redundancy_policy(
        inventory_records, missingness_result, quality_result
    )

    # FS-A: Minimal Admission Baseline (PRE_ADMISSION_HISTORY + ADMISSION_BASELINE only)
    fs_a_raw = [
        r.original_column_name
        for r in inventory_records
        if r.final_eligibility_recommendation == ELIGIBLE_CONFIRMED
        and r.feature_set_assignment == "FS_A_AND_FS_B"
    ]
    fs_a_allowlist = enforce_predictor_allowlist(
        fs_a_raw,
        fs_a_raw,
        inv_lookup,
        allowed_statuses={ELIGIBLE_CONFIRMED},
    )

    # FS-B: Publication-Supported Admission-Day Clinical Features (FS-A + ADMISSION_DAY_MEASUREMENT + DAY_ONE_LABORATORY)
    fs_b_raw = [
        r.original_column_name
        for r in inventory_records
        if r.final_eligibility_recommendation == ELIGIBLE_CONFIRMED
        and r.feature_set_assignment in {"FS_A_AND_FS_B", "FS_B_ADMISSION_DAY_MAIN"}
    ]
    fs_b_allowlist = enforce_predictor_allowlist(
        fs_b_raw,
        fs_b_raw,
        inv_lookup,
        allowed_statuses={ELIGIBLE_CONFIRMED},
    )

    # FS-C: Held conditional clinical sensitivity candidates (LVEF, echo, respiratory support, oxygen, acute renal failure, etc.)
    fs_c_held_candidates = [
        r.original_column_name
        for r in inventory_records
        if r.feature_set_assignment == "FS_C_CONDITIONAL_SENSITIVITY_HELD"
    ]

    def _feature_details(cols: list[str]) -> list[dict[str, Any]]:
        return [
            {
                "column_name": c,
                "normalized_name": inv_lookup[c].normalized_internal_name,
                "clinical_category": inv_lookup[c].clinical_category,
                "variable_type": inv_lookup[c].variable_type,
                "eligibility_status": inv_lookup[c].final_eligibility_recommendation,
                "publication_timing_window": inv_lookup[c].publication_timing_window,
                "documented_measurement_time": inv_lookup[c].documented_measurement_time,
                "documented_unit": inv_lookup[c].documented_unit,
                "redundancy_group": inv_lookup[c].redundancy_group,
                "required_preprocessing": inv_lookup[c].required_preprocessing_in_later_phases,
            }
            for c in cols
        ]

    fs_a_spec = {
        "feature_set_id": "FS-A",
        "name": "Minimal Admission Baseline",
        "proposed_role": "LIMITED_BASELINE_COMPARISON",
        "prediction_setting": "Minimal front-sheet demographics & pre-existing admission-note history",
        "available_for_modeling": False,
        "ready_for_actual_modeling": False,
        "scientific_approval_status": "PENDING_RESEARCHER_APPROVAL",
        "approval_status": "PENDING_RESEARCHER_APPROVAL",
        "predictor_count": len(fs_a_allowlist),
        "allowlist_columns": fs_a_allowlist,
        "predictors": _feature_details(fs_a_allowlist),
        "notes": (
            "Limited baseline comparison containing front-sheet demographics, admission logistics, and "
            "pre-existing chronic comorbidities from admission notes (PRE_ADMISSION_HISTORY / ADMISSION_BASELINE)."
        ),
        "missingness_and_redundancy_policy": stage_k_policy,
    }

    fs_b_spec = {
        "feature_set_id": "FS-B",
        "name": "Publication-Supported Admission-Day Clinical Features",
        "proposed_role": "PROPOSED_MAIN_CANDIDATE_FEATURE_SET",
        "prediction_setting": "Admission-Day Baseline Assessment Prediction (Retrospective Baseline Prognostic Modeling)",
        "available_for_modeling": False,
        "ready_for_actual_modeling": False,
        "scientific_approval_status": "PENDING_RESEARCHER_APPROVAL",
        "approval_status": "PENDING_RESEARCHER_APPROVAL",
        "predictor_count": len(fs_b_allowlist),
        "allowlist_columns": fs_b_allowlist,
        "added_admission_day_and_day_one_columns": [
            c for c in fs_b_allowlist if c not in set(fs_a_allowlist)
        ],
        "predictors": _feature_details(fs_b_allowlist),
        "scientific_condition": (
            "Proposed main candidate feature set combining FS-A with variable-level publication-supported "
            "ADMISSION_DAY_MEASUREMENT and DAY_ONE_LABORATORY variables (Zhang et al., Scientific Data 2021). "
            "Must NOT be used for modeling until scientific_approval_status == 'APPROVED' and ready_for_actual_modeling == true."
        ),
        "missingness_and_redundancy_policy": stage_k_policy,
    }

    fs_c_spec = {
        "feature_set_id": "FS-C",
        "name": "Extended Conditional Clinical Features",
        "proposed_role": "CONDITIONAL_CLINICAL_SENSITIVITY_ONLY",
        "prediction_setting": "Sensitivity specification contingent on inpatient timing verification",
        "available_for_modeling": False,
        "ready_for_actual_modeling": False,
        "scientific_approval_status": "PENDING_TIMING_VERIFICATION_AND_APPROVAL",
        "approval_status": "PENDING_TIMING_VERIFICATION_AND_APPROVAL",
        "base_clinical_allowlist": fs_b_allowlist,
        "base_clinical_predictor_count": len(fs_b_allowlist),
        "conditional_held_candidate_count": len(fs_c_held_candidates),
        "conditional_held_candidates": _feature_details(fs_c_held_candidates),
        "allowlist_columns": [],  # Strictly empty until conditional variables are individually verified and approved
        "strictly_excluded_from_fs_c": ["visit.times"],
        "rationale": (
            "Tracks inpatient echocardiography (LVEF, LVEDD, mitral/tricuspid Doppler), supportive therapies "
            "(respiratory.support, oxygen.inhalation), acute complications (acute.renal.failure, type.II.respiratory.failure), "
            "and unverified non-registry dictionary fields. Strictly barred from primary modeling."
        ),
    }

    med_verified = bool(medication_report.get("pre_prediction_timing_verified", False))
    fs_m_spec = {
        "feature_set_id": "FS-M",
        "name": "Separately Deferred Medication-Enhanced Specification",
        "proposed_role": "DEFERRED_MEDICATION_SENSITIVITY_SPECIFICATION",
        "prediction_setting": "Admission-day clinical set plus patient-level medication features (contingent on pre-T_0 timing)",
        "available_for_modeling": False,
        "ready_for_actual_modeling": False,
        "scientific_approval_status": "DEFERRED_UNAVAILABLE_PENDING_MEDICATION_TIMING",
        "status": medication_report.get("fs_c_status", "UNAVAILABLE_PENDING_MEDICATION_TIMING_VERIFICATION"),
        "pre_prediction_timing_verified": med_verified,
        "base_clinical_allowlist": fs_b_allowlist,
        "medication_predictor_count": 0,
        "allowlist_columns": [],
        "medication_aggregation_policy": medication_report.get("join_safety_policy", ""),
        "rationale": (
            "dat_md.csv exhibits 1:N patient multiplicity without verified pre-admission vs inpatient "
            "order timestamps. Separately deferred from clinical feature sets FS-A, FS-B, and FS-C."
        ),
    }

    return {
        "FS_A": fs_a_spec,
        "FS_B": fs_b_spec,
        "FS_C": fs_c_spec,
        "FS_M": fs_m_spec,
        "stage_k_policy": stage_k_policy,
    }
