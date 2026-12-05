"""Stage L: Deterministic cohort integrity, reconciled disposition, and approval-gate verification."""

from __future__ import annotations

from typing import Any

import pandas as pd

from cohort_definition.config import Phase03Config
from cohort_definition.disposition_reconciliation import (
    DEATH_RECONCILED_STATES,
    RECON_ROUTINE_HOME,
)
from cohort_definition.feature_eligibility import (
    ELIGIBLE_CONFIRMED,
    ClinicalFeatureInventoryRecord,
)
from cohort_definition.leakage_firewall import enforce_predictor_allowlist, is_hard_prohibited_column
from dataset_inspection.inventory import LoadedTable


def verify_cohort_and_feature_integrity(
    *,
    primary_table: LoadedTable,
    exclusion_result: dict[str, Any],
    cohort_build_result: dict[str, Any],
    feature_sets: dict[str, Any],
    inventory_records: list[ClinicalFeatureInventoryRecord],
    config: Phase03Config,
) -> dict[str, Any]:
    """Run exhaustive integrity assertions across cohorts, exclusion arithmetic, and approval gates."""
    pid_col = config.endpoint.patient_id_column
    target_col = config.endpoint.target_column
    inv_lookup = {r.original_column_name: r for r in inventory_records}

    n_initial = int(exclusion_result["n_initial"])
    ex_log = exclusion_result["exclusion_log"]
    cohort_indices = exclusion_result["cohort_indices"]
    recon_states = exclusion_result["reconciled_states"]
    cohort_dfs: dict[str, pd.DataFrame] = cohort_build_result["cohort_dataframes"]

    # 1. Verify non-overlapping exclusion arithmetic for EX-01..EX-07, EX-08A/B, EX-09/EX-10A/B
    cohort_a_excluded = sum(r.n_excluded for r in ex_log if r.rule_id in {f"EX-{i:02d}" for i in range(1, 8)})
    cohort_b_excluded = sum(r.n_excluded for r in ex_log if r.rule_id in {"EX-08A", "EX-08B"})
    cohort_c_excluded = sum(r.n_excluded for r in ex_log if r.rule_id in {"EX-09", "EX-10A", "EX-10B"})

    n_a = len(cohort_indices["cohort_A"])
    n_b = len(cohort_indices["cohort_B"])
    n_c = len(cohort_indices["cohort_C"])

    arithmetic_a_ok = (n_initial - cohort_a_excluded) == n_a
    arithmetic_b_ok = (n_a - cohort_b_excluded) == n_b
    arithmetic_c_ok = (n_b - cohort_c_excluded) == n_c

    # 2. Verify identifier uniqueness, zero missing IDs, and exact raw target preservation
    col_to_internal = {m.original_name: m.internal_name for m in primary_table.column_mappings}
    raw_source_by_pid: dict[str, str] = {}
    pid_internal = col_to_internal[pid_col]
    tgt_internal = col_to_internal[target_col]
    valid_pos = set(config.endpoint.positive_tokens)
    valid_neg = set(config.endpoint.negative_tokens)

    for idx in cohort_indices["cohort_A"]:
        pid_val = str(primary_table.df[pid_internal].iloc[idx]).strip()
        tgt_val = str(primary_table.df[tgt_internal].iloc[idx]).strip()
        raw_source_by_pid[pid_val] = tgt_val

    cohort_checks: dict[str, dict[str, Any]] = {}
    all_cohorts_valid = True
    fs_b_cols = feature_sets["FS_B"]["allowlist_columns"]

    for c_key, df in cohort_dfs.items():
        pids = [str(v).strip() for v in df[pid_col].tolist()]
        tgts = [str(v).strip() for v in df[target_col].tolist()]
        unique_ok = len(pids) == len(set(pids)) and all(p != "" for p in pids)
        valid_target_ok = all(t.lower() in (valid_pos | valid_neg) for t in tgts)
        preserved_raw_ok = all(pid in raw_source_by_pid and raw_source_by_pid[pid] == tgt for pid, tgt in zip(pids, tgts))
        predictor_cols = [c for c in df.columns if c not in {pid_col, target_col}]
        zero_prohibited_ok = not any(is_hard_prohibited_column(c) for c in predictor_cols)
        enforce_predictor_allowlist(
            predictor_cols,
            fs_b_cols,
            inv_lookup,
            allowed_statuses={ELIGIBLE_CONFIRMED},
        )

        idxs = cohort_indices[c_key]
        states = {recon_states[i] for i in idxs}
        if c_key == "cohort_B":
            disp_ok = not bool(states & DEATH_RECONCILED_STATES)
        elif c_key == "cohort_C":
            disp_ok = states <= {RECON_ROUTINE_HOME}
        else:
            disp_ok = True

        passed = unique_ok and valid_target_ok and preserved_raw_ok and zero_prohibited_ok and disp_ok
        if not passed:
            all_cohorts_valid = False
        cohort_checks[c_key] = {
            "row_count": len(df),
            "unique_identifiers_verified": unique_ok,
            "valid_binary_targets_only": valid_target_ok,
            "original_target_values_preserved": preserved_raw_ok,
            "zero_prohibited_predictors": zero_prohibited_ok,
            "disposition_invariant_verified": disp_ok,
            "passed": passed,
        }

    # 3. Verify feature sets and approval gate safety
    fs_a_cols = feature_sets["FS_A"]["allowlist_columns"]
    enforce_predictor_allowlist(fs_a_cols, fs_a_cols, inv_lookup, allowed_statuses={ELIGIBLE_CONFIRMED})
    enforce_predictor_allowlist(fs_b_cols, fs_b_cols, inv_lookup, allowed_statuses={ELIGIBLE_CONFIRMED})

    all_fs_unapproved_before_gate = all(
        feature_sets[k].get("ready_for_actual_modeling") is False
        and feature_sets[k].get("available_for_modeling") is False
        for k in ("FS_A", "FS_B", "FS_C", "FS_M")
    )

    overall_passed = (
        arithmetic_a_ok
        and arithmetic_b_ok
        and arithmetic_c_ok
        and all_cohorts_valid
        and set(fs_a_cols).issubset(set(fs_b_cols))
        and all_fs_unapproved_before_gate
    )

    return {
        "overall_integrity_passed": overall_passed,
        "exclusion_arithmetic_verified": {
            "cohort_A_arithmetic_ok": arithmetic_a_ok,
            "cohort_B_arithmetic_ok": arithmetic_b_ok,
            "cohort_C_arithmetic_ok": arithmetic_c_ok,
            "n_initial": n_initial,
            "cohort_A_excluded_sum": cohort_a_excluded,
            "n_cohort_A": n_a,
            "cohort_B_excluded_sum": cohort_b_excluded,
            "n_cohort_B": n_b,
            "cohort_C_excluded_sum": cohort_c_excluded,
            "n_cohort_C": n_c,
        },
        "cohort_checks": cohort_checks,
        "feature_set_checks": {
            "fs_a_subset_of_fs_b": set(fs_a_cols).issubset(set(fs_b_cols)),
            "fs_a_count": len(fs_a_cols),
            "fs_b_count": len(fs_b_cols),
            "fs_c_held_candidate_count": feature_sets["FS_C"]["conditional_held_candidate_count"],
            "fs_m_blocked_for_primary": not bool(feature_sets["FS_M"]["available_for_modeling"]),
            "all_candidate_feature_sets_pending_approval": all_fs_unapproved_before_gate,
        },
    }
