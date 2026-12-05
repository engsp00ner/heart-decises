"""Stages C & D: Deterministic cohort inclusion/exclusion rules and reconciled disposition filtering."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from cohort_definition.config import Phase03Config
from cohort_definition.disposition_reconciliation import (
    DEATH_RECONCILED_STATES,
    RECON_ALIVE_OTHER_DEST,
    RECON_ALIVE_UNKNOWN_DEST,
    RECON_DAMA,
    RECON_DEATH_CONCORDANT,
    RECON_DEATH_DESTINATION_ONLY,
    RECON_DEATH_OUTCOME_ONLY,
    RECON_FACILITY_TRANSFER,
    RECON_ROUTINE_HOME,
    RECON_UNKNOWN_OUTCOME,
    build_disposition_reconciliation_audit,
    reconcile_single_disposition,
)
from dataset_inspection.inventory import LoadedTable

DISPOSITION_ROUTINE_ALIVE = "alive_routine_discharge"
DISPOSITION_IN_HOSPITAL_DEATH = "in_hospital_death"
DISPOSITION_DAMA = "discharge_against_medical_advice"
DISPOSITION_TRANSFER_ALT = "facility_transfer_or_alternative"
DISPOSITION_UNKNOWN = "unknown_or_missing_disposition"


@dataclass(frozen=True)
class ExclusionLogRecord:
    """Single deterministic exclusion rule execution record without double-counting."""

    execution_order: int
    rule_id: str
    rule_name: str
    rule_description: str
    scientific_justification: str
    applicable_cohorts: str
    uses_prediction_time_only_info: bool
    n_evaluated: int
    n_excluded: int
    n_remaining: int
    excluded_pos_count: int
    excluded_neg_count: int
    excluded_missing_or_invalid_target_count: int
    remaining_pos_count: int
    remaining_neg_count: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize exclusion rule record for CSV tables and reports."""
        return {
            "execution_order": self.execution_order,
            "rule_id": self.rule_id,
            "rule_name": self.rule_name,
            "rule_description": self.rule_description,
            "scientific_justification": self.scientific_justification,
            "applicable_cohorts": self.applicable_cohorts,
            "uses_prediction_time_only_info": self.uses_prediction_time_only_info,
            "n_evaluated": self.n_evaluated,
            "n_excluded": self.n_excluded,
            "n_remaining": self.n_remaining,
            "excluded_pos_count": self.excluded_pos_count,
            "excluded_neg_count": self.excluded_neg_count,
            "excluded_missing_or_invalid_target_count": self.excluded_missing_or_invalid_target_count,
            "remaining_pos_count": self.remaining_pos_count,
            "remaining_neg_count": self.remaining_neg_count,
        }


def decode_binary_target(
    raw_val: Any,
    provisional_tokens: set[str],
    pos_tokens: set[str],
    neg_tokens: set[str],
) -> tuple[int | None, str]:
    """Decode binary endpoint strictly without equating missing or invalid codes to 0."""
    val = ("" if raw_val is None else str(raw_val)).strip()
    if val == "":
        return None, "missing_blank"
    low = val.lower()
    if low in provisional_tokens:
        return None, "missing_provisional"
    if low in pos_tokens:
        return 1, "valid_positive"
    if low in neg_tokens:
        return 0, "valid_negative"
    return None, "unsupported_encoding"


def classify_disposition(
    hosp_outcome_val: Any,
    dest_discharge_val: Any,
    provisional_tokens: set[str],
) -> str:
    """Map reconciled disposition state onto high-level cohort grouping labels."""
    state = reconcile_single_disposition(hosp_outcome_val, dest_discharge_val, provisional_tokens)[
        "reconciled_state"
    ]
    if state in DEATH_RECONCILED_STATES:
        return DISPOSITION_IN_HOSPITAL_DEATH
    if state == RECON_DAMA:
        return DISPOSITION_DAMA
    if state == RECON_FACILITY_TRANSFER:
        return DISPOSITION_TRANSFER_ALT
    if state == RECON_ROUTINE_HOME:
        return DISPOSITION_ROUTINE_ALIVE
    return DISPOSITION_UNKNOWN


def _count_target_states(
    indices: list[int],
    decoded_targets: list[int | None],
) -> tuple[int, int, int]:
    """Count positive, negative, and missing/invalid outcomes across row indices."""
    pos = sum(1 for i in indices if decoded_targets[i] == 1)
    neg = sum(1 for i in indices if decoded_targets[i] == 0)
    miss_inv = len(indices) - pos - neg
    return pos, neg, miss_inv


def apply_cohort_rules(
    primary_table: LoadedTable,
    config: Phase03Config,
) -> dict[str, Any]:
    """Apply deterministic EX-01..EX-10B rules sequentially using reconciled disposition states."""
    df = primary_table.df
    n_initial = len(df)
    provisional_tokens = set(config.provisional_missing_tokens)
    pos_tokens = set(config.endpoint.positive_tokens)
    neg_tokens = set(config.endpoint.negative_tokens)

    col_by_orig = {m.original_name: m.internal_name for m in primary_table.column_mappings}
    pid_internal = col_by_orig.get(config.endpoint.patient_id_column)
    target_internal = col_by_orig.get(config.endpoint.target_column)
    hosp_out_internal = col_by_orig.get(config.endpoint.in_hospital_outcome_column)
    dest_dis_internal = col_by_orig.get(config.endpoint.destination_discharge_column)
    incompat_internal = col_by_orig.get(config.cohort_rules.incompatible_population_column)

    if pid_internal is None:
        raise ValueError(f"Required patient ID column not found: {config.endpoint.patient_id_column}")
    if target_internal is None:
        raise ValueError(f"Required target column not found: {config.endpoint.target_column}")

    non_index_internals = [
        m.internal_name for m in primary_table.column_mappings if not m.is_blank_header
    ]
    if not non_index_internals:
        non_index_internals = list(df.columns)

    raw_pids = [("" if v is None else str(v)).strip() for v in df[pid_internal].tolist()]
    raw_targets = df[target_internal].tolist()
    decoded_pairs = [
        decode_binary_target(v, provisional_tokens, pos_tokens, neg_tokens) for v in raw_targets
    ]
    decoded_targets = [p[0] for p in decoded_pairs]
    target_statuses = [p[1] for p in decoded_pairs]

    hosp_vals = (
        df[hosp_out_internal].tolist() if hosp_out_internal is not None else [""] * n_initial
    )
    dest_vals = (
        df[dest_dis_internal].tolist() if dest_dis_internal is not None else [""] * n_initial
    )

    incompat_vals = (
        [("" if v is None else str(v)).strip().lower() for v in df[incompat_internal].tolist()]
        if incompat_internal is not None
        else [""] * n_initial
    )
    incompat_tokens = set(config.cohort_rules.incompatible_population_tokens)

    row_records = df[non_index_internals].to_dict(orient="records")
    row_signatures: list[tuple[str, ...]] = []
    row_is_empty: list[bool] = []
    for rec in row_records:
        sig = tuple(("" if rec[c] is None else str(rec[c])).strip() for c in non_index_internals)
        row_signatures.append(sig)
        row_is_empty.append(all(v == "" or v.lower() in provisional_tokens for v in sig))

    exclusion_log: list[ExclusionLogRecord] = []
    active = list(range(n_initial))

    def _record_step(
        order: int,
        rule_id: str,
        rule_name: str,
        description: str,
        justification: str,
        applicable_cohorts: str,
        uses_pred_time_only: bool,
        pool: list[int],
        excluded_set: set[int],
    ) -> list[int]:
        excluded = [i for i in pool if i in excluded_set]
        remaining = [i for i in pool if i not in excluded_set]
        ex_pos, ex_neg, ex_miss = _count_target_states(excluded, decoded_targets)
        rem_pos, rem_neg, _ = _count_target_states(remaining, decoded_targets)
        exclusion_log.append(
            ExclusionLogRecord(
                execution_order=order,
                rule_id=rule_id,
                rule_name=rule_name,
                rule_description=description,
                scientific_justification=justification,
                applicable_cohorts=applicable_cohorts,
                uses_prediction_time_only_info=uses_pred_time_only,
                n_evaluated=len(pool),
                n_excluded=len(excluded),
                n_remaining=len(remaining),
                excluded_pos_count=ex_pos,
                excluded_neg_count=ex_neg,
                excluded_missing_or_invalid_target_count=ex_miss,
                remaining_pos_count=rem_pos,
                remaining_neg_count=rem_neg,
            )
        )
        return remaining

    # EX-01..EX-07: Primary Cohort A
    active = _record_step(
        1,
        "EX-01",
        "EMPTY_RECORD",
        "Exclude records where all non-index fields are blank or missing tokens.",
        "Empty rows contain neither observational units nor clinical measurements.",
        "ALL_COHORTS (A, B, C)",
        True,
        active,
        {i for i in active if row_is_empty[i]},
    )
    active = _record_step(
        2,
        "EX-02",
        "MISSING_OR_INVALID_IDENTIFIER",
        f"Exclude records lacking a valid '{config.endpoint.patient_id_column}' identifier.",
        "Patient-level identity is mandatory for traceability and patient-grouped Step 04 splitting.",
        "ALL_COHORTS (A, B, C)",
        True,
        active,
        {i for i in active if raw_pids[i] == "" or raw_pids[i].lower() in provisional_tokens},
    )

    ex03_set: set[int] = set()
    if config.cohort_rules.deduplicate_exact_rows:
        seen_sigs: set[tuple[str, ...]] = set()
        for i in active:
            if row_signatures[i] in seen_sigs:
                ex03_set.add(i)
            else:
                seen_sigs.add(row_signatures[i])
    active = _record_step(
        3,
        "EX-03",
        "EXACT_DUPLICATE_RECORD",
        "Exclude exact duplicate rows across non-index columns, retaining the first canonical row.",
        "Exact duplicate exports inflate sample weights and create row-level leakage across splits.",
        "ALL_COHORTS (A, B, C)",
        True,
        active,
        ex03_set,
    )

    ex04_set: set[int] = set()
    if config.cohort_rules.exclude_conflicting_duplicate_ids:
        pid_counts = Counter(raw_pids[i] for i in active)
        conflicting_pids = {pid for pid, cnt in pid_counts.items() if cnt > 1}
        ex04_set = {i for i in active if raw_pids[i] in conflicting_pids}
    active = _record_step(
        4,
        "EX-04",
        "CONFLICTING_DUPLICATE_PATIENT_ID",
        f"Exclude unresolved duplicate '{config.endpoint.patient_id_column}' keys with conflicting row values.",
        "Ambiguous non-identical records sharing a patient-unique ID violate index-admission unit integrity.",
        "ALL_COHORTS (A, B, C)",
        True,
        active,
        ex04_set,
    )

    ex05_set: set[int] = set()
    if config.cohort_rules.enforce_incompatible_population_flag and incompat_internal is not None:
        ex05_set = {i for i in active if incompat_vals[i] in incompat_tokens}
    active = _record_step(
        5,
        "EX-05",
        "INCOMPATIBLE_SOURCE_POPULATION",
        "Exclude records explicitly flagged as non-target population (never excludes on lab missingness or extreme values).",
        "Preserves target hospitalized HF population consistency without measurement-driven selection bias.",
        "ALL_COHORTS (A, B, C)",
        True,
        active,
        ex05_set,
    )

    active = _record_step(
        6,
        "EX-06",
        "MISSING_PRIMARY_OUTCOME",
        f"Exclude records where '{config.endpoint.target_column}' is blank or a provisional missing token.",
        "Missing outcomes cannot be imputed or equated to negative (0) events.",
        "ALL_COHORTS (A, B, C)",
        False,
        active,
        {i for i in active if target_statuses[i] in {"missing_blank", "missing_provisional"}},
    )

    cohort_a_indices = _record_step(
        7,
        "EX-07",
        "UNSUPPORTED_OUTCOME_ENCODING",
        f"Exclude records where '{config.endpoint.target_column}' contains non-binary unrecognized codes.",
        "Non-binary target codes cannot be silently coerced into 0 or 1 labels.",
        "ALL_COHORTS (A, B, C)",
        False,
        active,
        {i for i in active if target_statuses[i] == "unsupported_encoding"},
    )

    # Full disposition reconciliation audit across initial records and Cohort A
    reconciliation = build_disposition_reconciliation_audit(
        hosp_vals, dest_vals, cohort_a_indices, provisional_tokens
    )
    recon_states = [
        rec["reconciled_state"] for rec in reconciliation["per_record_reconciliation"]
    ]
    dispositions = [
        classify_disposition(h, d, provisional_tokens) for h, d in zip(hosp_vals, dest_vals)
    ]

    # Cohort B sensitivity: separate EX-08A (outcome == Dead) from EX-08B (discordant DestinationDischarge == Died)
    after_ex08a = _record_step(
        8,
        "EX-08A",
        "CONFIRMED_IN_HOSPITAL_DEATH_OUTCOME_SOURCE",
        "Sensitivity exclusion of records reporting death in outcome.during.hospitalization (consistent with Phase 02 mortality source).",
        "Isolates confirmed inpatient mortality defined by outcome.during.hospitalization without silently blending discordant destination strings.",
        "COHORT_B_AND_C_SENSITIVITY",
        False,
        cohort_a_indices,
        {
            i
            for i in cohort_a_indices
            if recon_states[i] in {RECON_DEATH_CONCORDANT, RECON_DEATH_OUTCOME_ONLY}
        },
    )

    cohort_b_indices = _record_step(
        9,
        "EX-08B",
        "DISCORDANT_DESTINATION_DIED_SENSITIVITY",
        "Sensitivity exclusion of discordant records where DestinationDischarge='Died' but outcome.during.hospitalization!='Dead'.",
        "Makes discordant mortality sources between outcome.during.hospitalization and DestinationDischarge explicitly auditable without overwriting source columns.",
        "COHORT_B_AND_C_SENSITIVITY",
        False,
        after_ex08a,
        {i for i in after_ex08a if recon_states[i] == RECON_DEATH_DESTINATION_ONLY},
    )

    # Cohort C sensitivity: separate EX-09 (DAMA), EX-10A (documented facility transfers), EX-10B (Unknown/Other destinations)
    after_ex09 = _record_step(
        10,
        "EX-09",
        "DISCHARGE_AGAINST_MEDICAL_ADVICE_SENSITIVITY",
        "Sensitivity exclusion of discharge against medical advice / order (outcome.during.hospitalization='DischargeAgainstOrder').",
        "DAMA patients represent a distinct non-routine discharge pathway with altered follow-up risk.",
        "COHORT_C_SENSITIVITY",
        False,
        cohort_b_indices,
        {i for i in cohort_b_indices if recon_states[i] == RECON_DAMA},
    )

    after_ex10a = _record_step(
        11,
        "EX-10A",
        "DOCUMENTED_HEALTHCARE_FACILITY_TRANSFER_SENSITIVITY",
        "Sensitivity exclusion of alive patients with explicitly documented facility transfer (DestinationDischarge='HealthcareFacility' or transfer).",
        "Restricts Cohort C away from inter-facility transfers without conflating Unknown destinations with transfers.",
        "COHORT_C_SENSITIVITY",
        False,
        after_ex09,
        {i for i in after_ex09 if recon_states[i] == RECON_FACILITY_TRANSFER},
    )

    cohort_c_indices = _record_step(
        12,
        "EX-10B",
        "UNKNOWN_OR_OTHER_NON_ROUTINE_DESTINATION_SENSITIVITY",
        "Sensitivity exclusion of alive patients with Unknown, missing, or unmapped DestinationDischarge / outcome.during.hospitalization.",
        "Unknown and unmapped destinations are separated from HealthcareFacility transfers and excluded only for Cohort C strict routine-home sensitivity.",
        "COHORT_C_SENSITIVITY",
        False,
        after_ex10a,
        {
            i
            for i in after_ex10a
            if recon_states[i]
            in {RECON_ALIVE_UNKNOWN_DEST, RECON_ALIVE_OTHER_DEST, RECON_UNKNOWN_OUTCOME}
        },
    )

    return {
        "n_initial": n_initial,
        "cohort_indices": {
            "cohort_A": cohort_a_indices,
            "cohort_B": cohort_b_indices,
            "cohort_C": cohort_c_indices,
        },
        "exclusion_log": exclusion_log,
        "decoded_targets": decoded_targets,
        "target_statuses": target_statuses,
        "dispositions": dispositions,
        "reconciled_states": recon_states,
        "disposition_reconciliation": reconciliation,
        "raw_pids": raw_pids,
    }
