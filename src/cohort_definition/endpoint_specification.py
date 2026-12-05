"""Stage B: Revised prediction-setting adjudication, 4-concept separation, and early-event overlap audit."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from cohort_definition.config import Phase03Config
from dataset_inspection.dictionary_schema import DictionaryEntry, VariableSchemaRecord
from dataset_inspection.inventory import LoadedTable

_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")


@dataclass(frozen=True)
class EndpointSpecification:
    """Formal Stage B endpoint and prediction-setting specification separating 4 temporal concepts."""

    target_variable: str
    outcome_definition: str
    positive_and_negative_encoding: str
    prediction_setting_name: str
    proposed_prediction_time: str
    assessment_window: str
    sensitivity_landmark_prediction_time: str
    follow_up_origin: str
    follow_up_origin_empirical_diagnostic: str
    observation_horizon: str
    outcome_specificity: str
    eligible_target_population: str
    competing_event_handling: str
    missing_outcome_policy: str
    deployment_readiness_disclaimer: str
    evidence_sources: list[str]
    confidence_level: str
    remaining_limitations: list[str]
    required_researcher_approvals: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize endpoint specification to dictionary."""
        return asdict(self)


def _parse_numeric_col(
    table: LoadedTable,
    col_name: str,
    provisional_tokens: set[str],
) -> list[float | None] | None:
    mapping = next((m for m in table.column_mappings if m.original_name == col_name), None)
    if mapping is None:
        return None
    vals: list[float | None] = []
    for raw in table.df[mapping.internal_name].tolist():
        s = ("" if raw is None else str(raw)).strip()
        if s != "" and s.lower() not in provisional_tokens and _FLOAT_RE.match(s):
            vals.append(float(s))
        else:
            vals.append(None)
    return vals


def audit_early_events_during_assessment_window(
    primary_table: LoadedTable,
    cohort_a_indices: list[int],
    config: Phase03Config,
) -> dict[str, Any]:
    """Quantify early discharge, death, and readmission events occurring on Day 0 or Day 1."""
    provisional_tokens = set(config.provisional_missing_tokens)
    los_vals = _parse_numeric_col(primary_table, config.endpoint.los_column, provisional_tokens)
    death_times = _parse_numeric_col(
        primary_table, config.endpoint.death_time_column, provisional_tokens
    )
    readm_times = _parse_numeric_col(
        primary_table, config.endpoint.readmission_time_column, provisional_tokens
    )

    def _summarize(indices: list[int]) -> dict[str, Any]:
        n_total = len(indices)
        los_0 = sum(1 for i in indices if los_vals is not None and los_vals[i] is not None and los_vals[i] == 0.0)
        los_le_1 = sum(1 for i in indices if los_vals is not None and los_vals[i] is not None and los_vals[i] <= 1.0)
        death_le_1 = sum(1 for i in indices if death_times is not None and death_times[i] is not None and death_times[i] <= 1.0)
        readm_le_1 = sum(1 for i in indices if readm_times is not None and readm_times[i] is not None and readm_times[i] <= 1.0)
        any_early = sum(
            1
            for i in indices
            if (los_vals is not None and los_vals[i] is not None and los_vals[i] <= 1.0)
            or (death_times is not None and death_times[i] is not None and death_times[i] <= 1.0)
            or (readm_times is not None and readm_times[i] is not None and readm_times[i] <= 1.0)
        )
        return {
            "n_records": n_total,
            "discharge_day_0_count": los_0,
            "discharge_day_le_1_count": los_le_1,
            "death_time_le_1_day_count": death_le_1,
            "readmission_time_le_1_day_count": readm_le_1,
            "any_early_day0_day1_event_count": any_early,
        }

    all_idxs = list(range(primary_table.row_count))
    # Zigong v1.3 provides integer day-level timing without sub-day hour/minute timestamps
    subday_timestamp_cols = [
        m.original_name
        for m in primary_table.column_mappings
        if any(tok in m.original_name.lower() for tok in ("hour", "minute", "timestamp", "specimen_time"))
    ]
    intraday_landmark_verifiable = len(subday_timestamp_cols) > 0

    return {
        "initial_dataset_early_events": _summarize(all_idxs),
        "cohort_A_early_events": _summarize(cohort_a_indices),
        "subday_timestamp_columns_detected": subday_timestamp_cols,
        "precise_intraday_landmark_verifiable": intraday_landmark_verifiable,
        "study_paradigm_classification": "RETROSPECTIVE_BASELINE_PROGNOSTIC_MODELING",
        "real_time_deployment_ready_claimed": False,
        "scientific_interpretation": (
            "Zigong v1.3 provides calendar admission-day baseline characteristics and day-one laboratory panels "
            "without sub-day hour/minute specimen or event timestamps. Exact intra-day temporal ordering relative to "
            "Day 0/Day 1 discharges, deaths, or readmissions cannot be proven; therefore, the study must be framed "
            "explicitly as Retrospective Baseline Prognostic Modeling (not validated real-time triage deployment)."
        ),
    }


def adjudicate_endpoint(
    primary_table: LoadedTable,
    schema_records: list[VariableSchemaRecord],
    dictionary_index: dict[str, Any],
    outcome_result: dict[str, Any],
    config: Phase03Config,
    *,
    cohort_a_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Evaluate 4 temporal concepts, origin hypotheses, and assessment-window early-event overlap."""
    target_col = config.endpoint.target_column
    dict_entry: DictionaryEntry | None = (
        dictionary_index["by_exact"].get(target_col)
        or dictionary_index["by_normalized"].get(target_col.lower().replace(".", "_"))
    )
    target_schema = next(
        (
            r
            for r in schema_records
            if r.table_name == primary_table.table_name and r.original_column_name == target_col
        ),
        None,
    )
    target_outcome_rec = next(
        (
            r
            for r in outcome_result.get("outcome_records", [])
            if r.table_name == primary_table.table_name and r.exact_column_name == target_col
        ),
        None,
    )
    temporal_diag = next(
        (
            td
            for td in outcome_result.get("temporal_origin_diagnostics", [])
            if td.get("table_name") == primary_table.table_name
        ),
        None,
    )

    early_event_audit = audit_early_events_during_assessment_window(
        primary_table,
        cohort_a_indices if cohort_a_indices is not None else list(range(primary_table.row_count)),
        config,
    )

    official_def = (
        dict_entry.definition
        if dict_entry and dict_entry.definition
        else "Dataset-defined 28-day readmission indicator (dictionary definition unavailable)."
    )
    doc_enc = (
        dict_entry.documented_encoding
        if dict_entry and dict_entry.documented_encoding
        else "0 = No observed 28-day readmission, 1 = Observed 28-day readmission"
    )
    specificity = (
        target_outcome_rec.readmission_specificity
        if target_outcome_rec is not None
        else "UNKNOWN_NOT_ESTABLISHED_IN_DOCUMENTATION"
    )
    empirical_code = (
        temporal_diag.get("empirical_origin_diagnostic", "INSUFFICIENT_PAIRED_TIMING_RECORDS")
        if temporal_diag
        else "INSUFFICIENT_PAIRED_TIMING_RECORDS"
    )
    adm_hyp = temporal_diag.get("admission_origin_hypothesis", {}) if temporal_diag else {}
    dis_hyp = temporal_diag.get("discharge_origin_hypothesis", {}) if temporal_diag else {}
    dict_origin = (
        target_outcome_rec.follow_up_starting_point
        if target_outcome_rec is not None
        else "AMBIGUOUS_IN_DICTIONARY_ORIGIN_UNSPECIFIED"
    )

    if empirical_code == "CONSISTENT_WITH_DISCHARGE_ORIGIN_NOT_ADMISSION_ORIGIN":
        origin_summary = (
            "Empirical timing diagnostics favor a hospital-discharge follow-up origin "
            "(T_adm - dischargeDay in [0, 28]); verify against local data dictionary before freezing."
        )
        confidence = "MODERATE_EMPIRICAL_DISCHARGE_ORIGIN"
    elif empirical_code in {
        "CONSISTENT_WITH_ADMISSION_ORIGIN_OR_SHORT_LOS_OFFSET",
        "COMPATIBLE_WITH_BOTH_ADMISSION_AND_DISCHARGE_WINDOWS",
    }:
        origin_summary = (
            "Empirical timing diagnostics favor or remain compatible with an index-admission "
            "follow-up origin (0 <= re.admission.time..days.from.admission. <= 28), while official "
            "dictionary prose describes 28-day post-discharge follow-up. Preserve raw binary endpoint "
            "as 'dataset-defined 28-day readmission outcome'."
        )
        confidence = "CONDITIONAL_ADMISSION_ORIGIN_PENDING_APPROVAL"
    else:
        origin_summary = (
            "Unresolved or mixed follow-up origin semantics across dictionary documentation, "
            "Zhang et al. (2021) publication prose, and paired timing variables. "
            "Preserve raw binary endpoint as 'dataset-defined 28-day readmission outcome'."
        )
        confidence = "LOW_UNRESOLVED_ORIGIN_PENDING_APPROVAL"

    spec = EndpointSpecification(
        target_variable=target_col,
        outcome_definition=(
            f"Dataset-defined 28-day readmission outcome ({official_def}). "
            "Original binary labels are strictly preserved without reconstruction or relabeling to 30-day readmission."
        ),
        positive_and_negative_encoding=(
            f"Positive (1): tokens {list(config.endpoint.positive_tokens)}; "
            f"Negative (0): tokens {list(config.endpoint.negative_tokens)}; "
            f"Documented encoding: {doc_enc}."
        ),
        prediction_setting_name="Admission-Day Baseline Assessment Prediction (Retrospective Baseline Prognostic Modeling)",
        proposed_prediction_time=(
            "Completion of admission-day baseline clinical assessment and day-one laboratory panel (FS-B main candidate); "
            "FS-A provides a minimal pre-admission history / front-sheet baseline comparison."
        ),
        assessment_window=(
            f"{config.endpoint.assessment_window}. Admission-day / day-one documentation does NOT establish "
            "instantaneous hour-zero availability or rolling 24-hour specimen timestamps."
        ),
        sensitivity_landmark_prediction_time=config.endpoint.extended_landmark_window,
        follow_up_origin=origin_summary,
        follow_up_origin_empirical_diagnostic=empirical_code,
        observation_horizon=(
            "28 days (dataset-defined 28-day readmission horizon; strictly distinct from 30-day readmission)."
        ),
        outcome_specificity=(
            f"{specificity}. Publication and dictionary do not conclusively separate HF-specific vs all-cause "
            "or planned vs unplanned readmissions."
        ),
        eligible_target_population=(
            "Hospitalized patients with heart failure in Zigong Heart Failure Dataset v1.3 (dat.csv) "
            "meeting EX-01..EX-07 eligibility criteria (Cohort A primary candidate)."
        ),
        competing_event_handling=(
            "Cohort A retains confirmed in-hospital deaths and post-discharge deaths with valid binary outcome (0) "
            "under an observed-event estimand under competing mortality conditions. "
            "Cohort B (EX-08A/EX-08B) evaluates discharge-alive sensitivity."
        ),
        missing_outcome_policy=(
            "Blank, provisional missing, and non-binary target codes are excluded via EX-06/EX-07 and NEVER mapped to 0."
        ),
        deployment_readiness_disclaimer=(
            "Retrospective baseline prognostic modeling study ONLY. Because sub-day hour/minute measurement and "
            "event timestamps are absent in Zigong v1.3, validated real-time clinical deployment readiness is NOT claimed."
        ),
        evidence_sources=[
            "Zhang et al., Scientific Data 8, 46 (2021) (DOI: 10.1038/s41597-021-00835-9, PMC7865067)",
            "PhysioNet heart-failure-zigong v1.3 (https://physionet.org/content/heart-failure-zigong/1.3/)",
            f"Local data dictionary entry for '{target_col}' (origin field: {dict_origin})",
            f"Local temporal-origin empirical diagnostic: {empirical_code}",
        ],
        confidence_level=confidence,
        remaining_limitations=[
            "Admission-day / day-one collection does not prove instantaneous hour-zero triage availability.",
            "Absence of sub-day timestamps prevents strict intra-day landmark verification against Day 0/Day 1 events.",
            "Official binary endpoint zero-time (admission vs discharge) remains unverified in dictionary metadata.",
            "Planned vs unplanned and HF-specific vs all-cause readmission distinctions remain unverified.",
        ],
        required_researcher_approvals=[
            "RD-01: Approve Admission-Day Baseline Assessment Prediction (FS-B) as main retrospective setting with FS-A minimal baseline comparison.",
            "RD-02: Confirm operational wording 'dataset-defined 28-day readmission outcome' and review local Phase 02/03 temporal-origin counts.",
            "RD-03: Approve Cohort A primary population and reconciled Cohort B (EX-08A/EX-08B) / Cohort C (EX-09/EX-10A/EX-10B) sensitivity definitions.",
        ],
    )

    concept_matrix = [
        {
            "concept": "1. Prediction Time",
            "operational_definition": "End of Admission-Day Baseline Assessment (FS-B main candidate; FS-A minimal front-sheet/history comparison).",
            "sensitivity_alternative": "FS-C conditional inpatient variables (echocardiography/acute events/supports) only if timing verified.",
            "scientific_rule": "Explicitly framed as retrospective baseline prognostic modeling; NOT real-time hour-zero deployment.",
        },
        {
            "concept": "2. Assessment Window",
            "operational_definition": "Calendar day of admission (baseline vitals/scores) + Day 1 laboratory panel + admission-note history.",
            "sensitivity_alternative": "Early Day 0/Day 1 event overlap audited locally via dischargeDay<=1 and event time<=1.",
            "scientific_rule": "Do NOT equate calendar Day 1 documentation with instantaneous hour-zero or rolling 24h availability.",
        },
        {
            "concept": "3. Outcome Follow-Up Origin",
            "operational_definition": f"Empirically evaluated: {empirical_code} (dictionary: {dict_origin}).",
            "sensitivity_alternative": "Admission-origin (0 <= T_adm <= 28) vs Discharge-origin (0 <= T_adm - LOS <= 28).",
            "scientific_rule": "Binary endpoint does not inherit origin of another timing column; preserve raw labels unaltered.",
        },
        {
            "concept": "4. Outcome Observation Horizon",
            "operational_definition": "28 days (re.admission.within.28.days).",
            "sensitivity_alternative": "3-month and 6-month outcomes retained outside primary modeling task.",
            "scientific_rule": "Never rename to 30-day readmission and never overwrite 28-day labels using 3m/6m columns.",
        },
    ]

    hypothesis_comparison = [
        {
            "hypothesis": "Admission-Origin Interpretation",
            "definition": "28-day window begins at hospital admission (0 <= re.admission.time..days.from.admission. <= 28).",
            "paired_counts_summary": adm_hyp,
            "implication": "Compatible with Cohort A admission-day baseline modeling under observed-event competing mortality estimand.",
        },
        {
            "hypothesis": "Discharge-Origin Interpretation",
            "definition": "28-day window begins at hospital discharge (0 <= T_adm - dischargeDay <= 28).",
            "paired_counts_summary": dis_hyp,
            "implication": "If true, variable LOS shifts follow-up start; Cohort B evaluates discharge-alive sensitivity.",
        },
        {
            "hypothesis": "Unresolved / Mixed Semantics",
            "definition": "Dictionary omits explicit zero-time while publication cites 28d follow-up and timing counts days from admission.",
            "paired_counts_summary": {
                "n_r28_positive": temporal_diag.get("n_r28_positive") if temporal_diag else None,
                "n_r28_pos_with_timing": temporal_diag.get("n_r28_pos_with_timing") if temporal_diag else None,
                "empirical_diagnostic": empirical_code,
            },
            "implication": "Preserve original label unaltered and report strictly as 'dataset-defined 28-day readmission outcome'.",
        },
    ]

    return {
        "specification": spec,
        "concept_matrix": concept_matrix,
        "hypothesis_comparison": hypothesis_comparison,
        "early_event_window_audit": early_event_audit,
        "schema_summary": target_schema.to_dict() if target_schema else None,
        "outcome_audit_summary": target_outcome_rec.to_dict() if target_outcome_rec else None,
        "temporal_origin_diagnostic_detail": temporal_diag,
    }
