"""Stage H: Strict data leakage firewall, prohibited column audit, and allowlist enforcement."""

from __future__ import annotations

from typing import Any

from cohort_definition.cohort_rules import DISPOSITION_IN_HOSPITAL_DEATH, classify_disposition
from cohort_definition.config import Phase03Config
from cohort_definition.feature_eligibility import (
    ADMISSIBLE_STATUSES,
    ClinicalFeatureInventoryRecord,
)
from dataset_inspection.dictionary_schema import normalize_identifier_name
from dataset_inspection.inventory import LoadedTable

MANDATORY_PROHIBITED_COLUMNS: tuple[str, ...] = (
    "inpatient.number",
    "re.admission.within.28.days",
    "re.admission.within.3.months",
    "re.admission.within.6.months",
    "death.within.28.days",
    "death.within.3.months",
    "death.within.6.months",
    "time.of.death..days.from.admission.",
    "re.admission.time..days.from.admission.",
    "return.to.emergency.department.within.6.months",
    "time.to.emergency.department.within.6.months",
    "outcome.during.hospitalization",
)

EXPLICITLY_INVESTIGATED_NON_ADMISSION_COLUMNS: tuple[str, ...] = (
    "DestinationDischarge",
    "discharge.department",
    "dischargeDay",
    "visit.times",
)

ADDITIONAL_PROHIBITED_COLUMNS: tuple[str, ...] = (
    "follow.up.status",
    "admission.date",
    "source.population.flag",
)

PROHIBITED_NORMALIZED_SET: frozenset[str] = frozenset(
    normalize_identifier_name(c)
    for c in (
        MANDATORY_PROHIBITED_COLUMNS
        + EXPLICITLY_INVESTIGATED_NON_ADMISSION_COLUMNS
        + ADDITIONAL_PROHIBITED_COLUMNS
    )
)


class LeakageFirewallError(RuntimeError):
    """Raised whenever a prohibited, unverified, or non-allowlisted column attempts to enter predictors."""


def is_hard_prohibited_column(col_name: str) -> bool:
    """Return True if column matches a prohibited identifier, outcome, discharge, or blank-index name."""
    stripped = col_name.strip()
    if stripped == "" or stripped.lower().startswith("unnamed:") or stripped.startswith("__blank_col"):
        return True
    norm = normalize_identifier_name(col_name)
    if norm in PROHIBITED_NORMALIZED_SET:
        return True
    # Protect against any readmission / mortality / death / time-to-event / discharge variants
    if any(
        tok in norm
        for tok in (
            "readmission",
            "re_admission",
            "death",
            "mortality",
            "outcome_during",
            "destinationdischarge",
            "destination_discharge",
            "discharge_department",
            "dischargeday",
            "discharge_day",
            "follow_up",
            "followup",
        )
    ):
        return True
    return False


def enforce_predictor_allowlist(
    candidate_columns: list[str],
    allowlist: list[str],
    inventory_lookup: dict[str, ClinicalFeatureInventoryRecord],
    *,
    allowed_statuses: set[str] | None = None,
) -> list[str]:
    """Enforce strict allowlist + hard blacklist + eligibility verification on predictor columns."""
    permitted_statuses = allowed_statuses or ADMISSIBLE_STATUSES
    allow_set = set(allowlist)

    for col in candidate_columns:
        if is_hard_prohibited_column(col):
            raise LeakageFirewallError(
                f"LEAKAGE FIREWALL BLOCKED prohibited column from predictor matrix: {col!r}"
            )
        if col not in allow_set:
            raise LeakageFirewallError(
                f"LEAKAGE FIREWALL BLOCKED non-allowlisted column from predictor matrix: {col!r}"
            )
        rec = inventory_lookup.get(col)
        if rec is None:
            raise LeakageFirewallError(
                f"LEAKAGE FIREWALL BLOCKED unknown column absent from verified inventory: {col!r}"
            )
        if rec.final_eligibility_recommendation not in permitted_statuses:
            raise LeakageFirewallError(
                f"LEAKAGE FIREWALL BLOCKED column {col!r} with ineligible status "
                f"{rec.final_eligibility_recommendation!r}"
            )

    return [col for col in candidate_columns]


def enforce_approved_modeling_feature_set(
    candidate_columns: list[str],
    feature_set_spec: dict[str, Any],
    inventory_lookup: dict[str, ClinicalFeatureInventoryRecord],
    *,
    require_scientific_approval: bool = True,
    allow_conditional_features: bool = False,
) -> list[str]:
    """Fail closed unless a feature-set artifact is explicitly approved and free of conditional/leaking features."""
    if require_scientific_approval:
        if feature_set_spec.get("ready_for_actual_modeling") is not True:
            raise LeakageFirewallError(
                f"FEATURE SET NOT READY FOR ACTUAL MODELING: {feature_set_spec.get('feature_set_id')!r} "
                f"(scientific_approval_status={feature_set_spec.get('scientific_approval_status')!r})."
            )
        if feature_set_spec.get("scientific_approval_status") != "APPROVED":
            raise LeakageFirewallError(
                f"UNAPPROVED FEATURE SET REJECTED: {feature_set_spec.get('feature_set_id')!r} "
                f"requires explicit researcher approval before modeling."
            )

    allowlist = list(feature_set_spec.get("allowlist_columns", []))
    allowed_statuses = {"ELIGIBLE_CONFIRMED"}
    if allow_conditional_features:
        allowed_statuses.add("ELIGIBLE_CONDITIONAL")

    return enforce_predictor_allowlist(
        candidate_columns,
        allowlist,
        inventory_lookup,
        allowed_statuses=allowed_statuses,
    )


def _check_missingness_outcome_proxy_diagnostics(
    primary_table: LoadedTable,
    inventory_records: list[ClinicalFeatureInventoryRecord],
    config: Phase03Config,
) -> list[dict[str, Any]]:
    """Flag candidate predictors whose missingness differs sharply by in-hospital mortality (timing leak risk)."""
    provisional_tokens = set(config.provisional_missing_tokens)
    col_map = {m.original_name: m.internal_name for m in primary_table.column_mappings}
    hosp_col = col_map.get(config.endpoint.in_hospital_outcome_column)
    dest_col = col_map.get(config.endpoint.destination_discharge_column)
    if hosp_col is None and dest_col is None:
        return []

    hosp_vals = primary_table.df[hosp_col].tolist() if hosp_col else [""] * primary_table.row_count
    dest_vals = primary_table.df[dest_col].tolist() if dest_col else [""] * primary_table.row_count
    is_death = [
        classify_disposition(h, d, provisional_tokens) == DISPOSITION_IN_HOSPITAL_DEATH
        for h, d in zip(hosp_vals, dest_vals)
    ]
    n_death = sum(1 for x in is_death if x)
    n_alive = len(is_death) - n_death
    if n_death == 0 or n_alive == 0:
        return []

    alerts: list[dict[str, Any]] = []
    for rec in inventory_records:
        if rec.final_eligibility_recommendation not in ADMISSIBLE_STATUSES:
            continue
        internal = col_map.get(rec.original_column_name)
        if internal is None:
            continue
        vals = primary_table.df[internal].tolist()
        miss_flags = [
            ("" if v is None else str(v)).strip() == ""
            or ("" if v is None else str(v)).strip().lower() in provisional_tokens
            for v in vals
        ]
        death_miss_rate = sum(1 for m, d in zip(miss_flags, is_death) if d and m) / n_death
        alive_miss_rate = sum(1 for m, d in zip(miss_flags, is_death) if (not d) and m) / n_alive
        gap = abs(death_miss_rate - alive_miss_rate)
        if gap >= 0.30:
            alerts.append(
                {
                    "column_name": rec.original_column_name,
                    "eligibility_status": rec.final_eligibility_recommendation,
                    "missing_rate_in_hospital_deaths": round(death_miss_rate, 4),
                    "missing_rate_survivors": round(alive_miss_rate, 4),
                    "absolute_missingness_gap": round(gap, 4),
                    "diagnostic_note": (
                        "Substantial missingness differential between in-hospital deaths and survivors; "
                        "verify test is ordered at admission rather than post-triage."
                    ),
                }
            )
    return alerts


def audit_leakage_firewall(
    inventory_records: list[ClinicalFeatureInventoryRecord],
    primary_table: LoadedTable,
    config: Phase03Config,
) -> dict[str, Any]:
    """Verify prohibited columns, investigated non-admission variables, and missingness-proxy risks."""
    by_orig = {r.original_column_name: r for r in inventory_records}
    by_norm = {r.normalized_internal_name: r for r in inventory_records}

    mandatory_audit: list[dict[str, Any]] = []
    all_mandatory_blocked = True
    for col in MANDATORY_PROHIBITED_COLUMNS:
        rec = by_orig.get(col) or by_norm.get(normalize_identifier_name(col))
        present = rec is not None
        blocked = True if not present else (rec.final_eligibility_recommendation not in ADMISSIBLE_STATUSES)
        if present and not blocked:
            all_mandatory_blocked = False
        mandatory_audit.append(
            {
                "column_name": col,
                "present_in_source": present,
                "eligibility_status": rec.final_eligibility_recommendation if rec else "ABSENT_FROM_TABLE",
                "blocked_from_predictors": blocked,
            }
        )

    investigated_audit: list[dict[str, Any]] = []
    for col in EXPLICITLY_INVESTIGATED_NON_ADMISSION_COLUMNS:
        rec = by_orig.get(col) or by_norm.get(normalize_identifier_name(col))
        present = rec is not None
        blocked = True if not present else (rec.final_eligibility_recommendation not in ADMISSIBLE_STATUSES)
        if present and not blocked:
            all_mandatory_blocked = False
        investigated_audit.append(
            {
                "column_name": col,
                "present_in_source": present,
                "eligibility_status": rec.final_eligibility_recommendation if rec else "ABSENT_FROM_TABLE",
                "blocked_from_predictors": blocked,
                "rationale": rec.inclusion_or_exclusion_rationale if rec else "Not present in table",
            }
        )

    blank_or_index_cols = [
        r.original_column_name
        for r in inventory_records
        if r.final_eligibility_recommendation == "EXCLUDED_STRUCTURAL_INDEX"
    ]
    missingness_proxy_alerts = _check_missingness_outcome_proxy_diagnostics(
        primary_table, inventory_records, config
    )

    return {
        "step_03_prediction_setting": config.endpoint.proposed_prediction_time,
        "step_03_assessment_window": config.endpoint.assessment_window,
        "phase_02_preliminary_diagnostic_note": (
            "Phase 02 preliminary discharge-time leakage audit is retained for traceability ONLY and does NOT "
            "govern final Step 03 eligibility or firewall decisions."
        ),
        "allowlist_enforcement_active": True,
        "approval_gate_enforced": True,
        "all_mandatory_prohibited_blocked": all_mandatory_blocked,
        "mandatory_prohibited_audit": mandatory_audit,
        "explicitly_investigated_columns": investigated_audit,
        "structural_index_columns_blocked": blank_or_index_cols,
        "missingness_proxy_alerts": missingness_proxy_alerts,
        "firewall_status": "PASS_ZERO_PROHIBITED_COLUMNS_ADMITTED" if all_mandatory_blocked else "FAIL",
    }
