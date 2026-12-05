"""Stage E: Competing mortality, reconciled disposition overlap, and 7-criterion survival feasibility."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from cohort_definition.cohort_rules import decode_binary_target
from cohort_definition.config import Phase03Config
from cohort_definition.disposition_reconciliation import (
    DEATH_RECONCILED_STATES,
    RECONCILED_DISPOSITION_ORDER,
)
from dataset_inspection.inventory import LoadedTable

_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")


def _parse_float_series(
    table: LoadedTable,
    col_name: str,
    provisional_tokens: set[str],
) -> list[float | None] | None:
    """Parse an optional numeric timing/LOS column without modifying source values."""
    mapping = next((m for m in table.column_mappings if m.original_name == col_name), None)
    if mapping is None:
        return None
    out: list[float | None] = []
    for raw in table.df[mapping.internal_name].tolist():
        val = ("" if raw is None else str(raw)).strip()
        if val != "" and val.lower() not in provisional_tokens and _FLOAT_RE.match(val):
            out.append(float(val))
        else:
            out.append(None)
    return out


def _parse_binary_col(
    table: LoadedTable,
    col_name: str,
    provisional_tokens: set[str],
    pos_tokens: set[str],
    neg_tokens: set[str],
) -> list[int | None] | None:
    """Decode an optional binary endpoint column strictly."""
    mapping = next((m for m in table.column_mappings if m.original_name == col_name), None)
    if mapping is None:
        return None
    return [
        decode_binary_target(v, provisional_tokens, pos_tokens, neg_tokens)[0]
        for v in table.df[mapping.internal_name].tolist()
    ]


def _parse_text_col(
    table: LoadedTable,
    col_name: str,
) -> list[str] | None:
    mapping = next((m for m in table.column_mappings if m.original_name == col_name), None)
    if mapping is None:
        return None
    return [("" if v is None else str(v)).strip() for v in table.df[mapping.internal_name].tolist()]


def analyze_competing_outcomes(
    primary_table: LoadedTable,
    exclusion_result: dict[str, Any],
    outcome_result: dict[str, Any],
    endpoint_result: dict[str, Any],
    config: Phase03Config,
) -> dict[str, Any]:
    """Audit reconciled dispositions, event ordering, and 7-criterion competing-risk feasibility."""
    provisional_tokens = set(config.provisional_missing_tokens)
    pos_tokens = set(config.endpoint.positive_tokens)
    neg_tokens = set(config.endpoint.negative_tokens)

    decoded_r28: list[int | None] = exclusion_result["decoded_targets"]
    recon_states: list[str] = exclusion_result["reconciled_states"]
    cohort_indices: dict[str, list[int]] = exclusion_result["cohort_indices"]
    cohort_a = cohort_indices["cohort_A"]
    cohort_a_set = set(cohort_a)

    m28 = _parse_binary_col(
        primary_table, "death.within.28.days", provisional_tokens, pos_tokens, neg_tokens
    )
    m3m = _parse_binary_col(
        primary_table, "death.within.3.months", provisional_tokens, pos_tokens, neg_tokens
    )
    m6m = _parse_binary_col(
        primary_table, "death.within.6.months", provisional_tokens, pos_tokens, neg_tokens
    )
    r3m = _parse_binary_col(
        primary_table, "re.admission.within.3.months", provisional_tokens, pos_tokens, neg_tokens
    )
    r6m = _parse_binary_col(
        primary_table, "re.admission.within.6.months", provisional_tokens, pos_tokens, neg_tokens
    )

    death_time = _parse_float_series(
        primary_table, config.endpoint.death_time_column, provisional_tokens
    )
    readm_time = _parse_float_series(
        primary_table, config.endpoint.readmission_time_column, provisional_tokens
    )
    followup_col = _parse_text_col(primary_table, "follow.up.status")

    # 1. Reconciled disposition summary across initial records and Cohort A
    disposition_summary: list[dict[str, Any]] = []
    for st in RECONCILED_DISPOSITION_ORDER:
        all_idxs = [i for i, val in enumerate(recon_states) if val == st]
        ca_idxs = [i for i in all_idxs if i in cohort_a_set]
        disposition_summary.append(
            {
                "disposition_group": st,
                "initial_total_count": len(all_idxs),
                "cohort_A_retained_count": len(ca_idxs),
                "cohort_A_r28_positive": sum(1 for i in ca_idxs if decoded_r28[i] == 1),
                "cohort_A_r28_negative": sum(1 for i in ca_idxs if decoded_r28[i] == 0),
                "initial_r28_missing_or_invalid": sum(1 for i in all_idxs if decoded_r28[i] is None),
            }
        )

    # 2. Mortality event ordering within Cohort A
    ordering_counts: Counter[str] = Counter()
    for i in cohort_a:
        is_inhosp = recon_states[i] in DEATH_RECONCILED_STATES
        d28 = m28[i] if m28 is not None else None
        d3m = m3m[i] if m3m is not None else None
        d6m = m6m[i] if m6m is not None else None
        r28_val = decoded_r28[i]
        t_death = death_time[i] if death_time is not None else None
        t_readm = readm_time[i] if readm_time is not None else None

        if is_inhosp:
            ordering_counts["in_hospital_mortality_prior_to_discharge"] += 1
        elif d28 == 1:
            if r28_val == 0:
                ordering_counts["post_discharge_death_within_28d_without_readmission"] += 1
            elif r28_val == 1:
                if t_death is not None and t_readm is not None:
                    if t_death >= t_readm:
                        ordering_counts["death_within_28d_after_recorded_readmission"] += 1
                    else:
                        ordering_counts["death_within_28d_before_readmission_contradiction"] += 1
                else:
                    ordering_counts["death_within_28d_with_readmission_unknown_ordering"] += 1
        elif d3m == 1 or d6m == 1 or (t_death is not None and t_death > 28.0):
            ordering_counts["death_outside_28d_primary_horizon"] += 1

    # 3. Cohort-level mortality overlap summary
    cohort_mortality_overlap: list[dict[str, Any]] = []
    for c_name, idxs in cohort_indices.items():
        inhosp_cnt = sum(1 for i in idxs if recon_states[i] in DEATH_RECONCILED_STATES)
        d28_cnt = sum(1 for i in idxs if m28 is not None and m28[i] == 1)
        d28_no_r28 = sum(
            1 for i in idxs if m28 is not None and m28[i] == 1 and decoded_r28[i] == 0
        )
        d28_with_r28 = sum(
            1 for i in idxs if m28 is not None and m28[i] == 1 and decoded_r28[i] == 1
        )
        cohort_mortality_overlap.append(
            {
                "cohort_name": c_name,
                "n_records": len(idxs),
                "in_hospital_deaths": inhosp_cnt,
                "death_within_28d_total": d28_cnt,
                "death_within_28d_without_readmission": d28_no_r28,
                "death_within_28d_with_readmission": d28_with_r28,
            }
        )

    # 4. Rigorous 7-Criterion Competing-Risk Feasibility Audit
    ep_diag = endpoint_result["specification"].follow_up_origin_empirical_diagnostic
    origin_verified = ep_diag in {
        "CONSISTENT_WITH_DISCHARGE_ORIGIN_NOT_ADMISSION_ORIGIN",
    }

    unknown_ord = ordering_counts.get("death_within_28d_with_readmission_unknown_ordering", 0)
    contradiction_ord = ordering_counts.get("death_within_28d_before_readmission_contradiction", 0)
    event_ordering_verified = unknown_ord == 0 and contradiction_ord == 0

    # Follow-up completeness & censoring time column detection
    censoring_cols = [
        m.original_name
        for m in primary_table.column_mappings
        if any(
            tok in m.original_name.lower()
            for tok in ("last_contact", "censor_time", "last_follow", "followup_days", "follow_up_days")
        )
    ]
    has_last_followup_time = len(censoring_cols) > 0

    lost_or_missing_followup = 0
    if followup_col is not None:
        for i in cohort_a:
            val = followup_col[i].lower()
            if val == "" or val in provisional_tokens or any(k in val for k in ("lost", "incomplete", "missing", "drop")):
                lost_or_missing_followup += 1
        followup_completeness_verified = lost_or_missing_followup == 0
    else:
        followup_completeness_verified = False

    admin_censoring_verified = has_last_followup_time and followup_completeness_verified

    # Missing event-time among event-positive cases vs absence ambiguity
    r28_pos_missing_time = sum(
        1 for i in cohort_a if decoded_r28[i] == 1 and (readm_time is None or readm_time[i] is None)
    )
    r28_neg_with_time = sum(
        1 for i in cohort_a if decoded_r28[i] == 0 and readm_time is not None and readm_time[i] is not None
    )
    d28_pos_missing_time = sum(
        1
        for i in cohort_a
        if (m28 is not None and m28[i] == 1) and (death_time is None or death_time[i] is None)
    )
    inhosp_missing_death_time = sum(
        1
        for i in cohort_a
        if recon_states[i] in DEATH_RECONCILED_STATES and (death_time is None or death_time[i] is None)
    )
    r28_neg_no_time = sum(
        1 for i in cohort_a if decoded_r28[i] == 0 and (readm_time is None or readm_time[i] is None)
    )

    has_death_time = death_time is not None and any(v is not None for v in death_time)
    has_readm_time = readm_time is not None and any(v is not None for v in readm_time)

    # All 7 conditions must hold before survival modeling can even be conditionally considered
    all_seven_ok = (
        has_death_time
        and has_readm_time
        and origin_verified
        and event_ordering_verified
        and followup_completeness_verified
        and has_last_followup_time
        and admin_censoring_verified
        and r28_pos_missing_time == 0
        and d28_pos_missing_time == 0
    )

    feasibility_verdict = (
        "CONDITIONALLY_FEASIBLE_ONLY_UNDER_EXPLICIT_SURVIVAL_ASSUMPTIONS"
        if all_seven_ok
        else "NOT_ESTABLISHED_INSUFFICIENT_CENSORING_AND_FOLLOW_UP_EVIDENCE"
    )

    cross_horizon_checks = list(outcome_result.get("cross_horizon_checks", []))
    contradiction_total = sum(int(c.get("contradiction_count", 0)) for c in cross_horizon_checks)

    return {
        "disposition_summary": disposition_summary,
        "event_ordering_counts_cohort_A": {
            "in_hospital_mortality_prior_to_discharge": ordering_counts[
                "in_hospital_mortality_prior_to_discharge"
            ],
            "post_discharge_death_within_28d_without_readmission": ordering_counts[
                "post_discharge_death_within_28d_without_readmission"
            ],
            "death_within_28d_after_recorded_readmission": ordering_counts[
                "death_within_28d_after_recorded_readmission"
            ],
            "death_within_28d_before_readmission_contradiction": contradiction_ord,
            "death_within_28d_with_readmission_unknown_ordering": unknown_ord,
            "death_outside_28d_primary_horizon": ordering_counts[
                "death_outside_28d_primary_horizon"
            ],
        },
        "cohort_mortality_overlap": cohort_mortality_overlap,
        "competing_risk_survival_feasibility": {
            "has_death_time_column": has_death_time,
            "has_readmission_time_column": has_readm_time,
            "criterion_1_endpoint_time_origin_verified": origin_verified,
            "criterion_2_event_ordering_verified": event_ordering_verified,
            "criterion_3_follow_up_completeness_verified": followup_completeness_verified,
            "criterion_4_last_known_follow_up_time_column_present": has_last_followup_time,
            "criterion_5_administrative_censoring_verified": admin_censoring_verified,
            "criterion_6_r28_positive_missing_event_time_count": r28_pos_missing_time,
            "criterion_6_d28_positive_missing_death_time_count": d28_pos_missing_time,
            "criterion_6_inhosp_death_missing_death_time_count": inhosp_missing_death_time,
            "criterion_7_r28_negative_without_time_count_ambiguous_vs_no_event": r28_neg_no_time,
            "criterion_7_r28_negative_with_populated_readm_time_count": r28_neg_with_time,
            "follow_up_lost_or_missing_count": lost_or_missing_followup,
            "censoring_columns_detected": censoring_cols,
            "unknown_ordering_28d_deaths": unknown_ord,
            "formal_fine_gray_or_csh_feasible_without_censoring_assumptions": all_seven_ok,
            "feasibility_verdict": feasibility_verdict,
            "absence_of_event_time_interpretation": (
                "An empty entry in re.admission.time..days.from.admission. or time.of.death..days.from.admission. "
                "cannot distinguish true absence of an event over complete 28-day follow-up from missing timing/unrecorded "
                "censoring unless last-contact censoring times and complete follow-up indicators are present."
            ),
            "recommended_modeling_policy": (
                "Retain the original binary dataset-defined 28-day readmission endpoint under an explicit observed-event "
                "estimand in Cohort A unless a separately approved survival-analysis protocol establishes verified censoring "
                "times and event ordering. Never claim Fine-Gray subdistribution or cause-specific hazards from presence "
                "of raw event-time columns alone."
            ),
        },
        "cross_horizon_checks": cross_horizon_checks,
        "cross_horizon_total_contradictions": contradiction_total,
        "secondary_horizon_policy": (
            "3-month and 6-month readmission/mortality columns remain strictly outside the primary 28-day modeling task "
            "and are never used to alter or impute 28-day labels."
        ),
        "r3m_present": r3m is not None,
        "r6m_present": r6m is not None,
    }
