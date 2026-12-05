"""Stage I: Preliminary discharge-time data leakage audit using dictionary semantics."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from dataset_inspection.dictionary_schema import DictionaryEntry, VariableSchemaRecord
from dataset_inspection.governance import RestrictedSafeLogger

PRELIMINARY_LEAKAGE_CLASSES = (
    "Likely identifier",
    "Likely outcome",
    "Likely post-prediction information",
    "Timing verification required",
    "No obvious leakage detected",
    "Unresolved",
)


@dataclass
class LeakageCandidateRecord:
    """Preliminary leakage audit record carrying all 8 separated classification fields."""

    table_name: str
    original_column_name: str
    normalized_name: str
    provisional_category: str
    variable_type: str
    documented_timing: str
    identifier_status: str
    outcome_status: str
    preliminary_classification: str
    classification_basis: str
    evidence_source: str
    confidence_level: str
    rationale: str
    step_03_action: str
    scientific_caveat: str = "PRELIMINARY_HEURISTIC_NOT_FINAL_ELIGIBILITY"

    def to_dict(self) -> dict[str, Any]:
        """Serialize leakage candidate record with all 8 separated audit columns."""
        return {
            "table_name": self.table_name,
            "original_column_name": self.original_column_name,
            "normalized_name": self.normalized_name,
            "provisional_category": self.provisional_category,
            "clinical_category": self.provisional_category,
            "variable_type": self.variable_type,
            "documented_timing": self.documented_timing,
            "documented_measurement_timing": self.documented_timing,
            "identifier_status": self.identifier_status,
            "outcome_status": self.outcome_status,
            "preliminary_classification": self.preliminary_classification,
            "potential_leakage_status": self.preliminary_classification,
            "classification_basis": self.classification_basis,
            "evidence_source": self.evidence_source,
            "confidence_level": self.confidence_level,
            "rationale": self.rationale,
            "step_03_action": self.step_03_action,
            "scientific_caveat": self.scientific_caveat,
        }


def _classify_variable_leakage(
    rec: VariableSchemaRecord,
    dict_entry: DictionaryEntry | None,
) -> tuple[str, str, str, str, str, str]:
    """Classify discharge-time leakage risk from dictionary semantics first, then column structure."""
    norm = rec.normalized_name
    timing_text = (rec.documented_timing or (dict_entry.timing if dict_entry else "")).strip().lower()
    def_text = (dict_entry.definition if dict_entry else "").strip().lower()
    combined_doc = f"{timing_text} {def_text}"

    # 1. Identifiers (dictionary-verified or candidate)
    if (
        rec.provisional_category == "Identifiers"
        or rec.potential_identifier_status
        in {
            "dictionary_verified_patient_identifier",
            "dictionary_verified_episode_identifier",
            "patient_identifier_candidate",
            "heuristic_episode_or_patient_identifier_unverified",
            "row_index_candidate",
        }
    ):
        is_dict_id = rec.potential_identifier_status.startswith("dictionary_verified") or (
            dict_entry is not None and rec.provisional_category == "Identifiers"
        )
        return (
            "Likely identifier",
            "dictionary_confirmed" if is_dict_id else "heuristic_rule",
            rec.evidence_source,
            "HIGH" if is_dict_id else "MEDIUM",
            "Identifier or row-index column; exclude as model predictor (retain patient/record ID only for grouping/traceability).",
            "EXCLUDE_AS_PREDICTOR_RETAIN_FOR_GROUPING_IF_PATIENT_ID",
        )

    # 2. Event timing & post-discharge follow-up information
    if rec.provisional_category == "Follow-up variables" or rec.outcome_status in {
        "event_timing_variable",
        "follow_up_tracking_variable",
    } or (
        dict_entry is not None
        and any(p in combined_doc for p in ("follow-up", "after discharge", "post-discharge", "days from admission to readmission", "days from admission to death"))
        and rec.provisional_category != "Outcome variables"
    ):
        has_doc = dict_entry is not None and bool(combined_doc.strip())
        return (
            "Likely post-prediction information",
            "dictionary_confirmed" if has_doc else "heuristic_rule",
            rec.evidence_source,
            "HIGH",
            "Contains follow-up, time-to-event, or post-discharge information unavailable at hospital discharge.",
            "EXCLUDE_POST_DISCHARGE_LEAKAGE",
        )

    # 3. Target & competing outcomes
    if rec.provisional_category == "Outcome variables" or rec.outcome_status in {
        "primary_readmission_outcome",
        "secondary_readmission_outcome",
        "mortality_outcome",
        "in_hospital_outcome",
        "emergency_return_outcome",
    }:
        return (
            "Likely outcome",
            "dictionary_confirmed" if dict_entry else "heuristic_rule",
            rec.evidence_source,
            "HIGH" if dict_entry else "MEDIUM",
            "Target readmission, mortality, emergency return, or hospitalization outcome variable.",
            "TARGET_OR_COMPETING_OUTCOME_NEVER_USE_AS_PREDICTOR",
        )

    # 4. Discharge-adjacent administrative variables (require proxy/timing verification)
    if rec.provisional_category == "Discharge information" or any(
        k in norm for k in ("destination_discharge", "destinationdischarge", "discharge_department", "discharge_way", "hospital_cost", "total_cost")
    ):
        return (
            "Timing verification required",
            "dictionary_confirmed" if dict_entry else "heuristic_rule",
            rec.evidence_source,
            "HIGH" if dict_entry else "MEDIUM",
            "Discharge-time or administrative field (e.g., disposition, length of stay, ward) requires verification against in-hospital death / disposition leakage.",
            "VERIFY_DISCHARGE_AVAILABILITY_AND_PROXY_RISK_IN_STEP_03",
        )

    # 5. Dictionary-confirmed admission / pre-discharge / baseline timing
    if dict_entry is not None and any(
        k in timing_text for k in ("admission", "baseline", "pre-discharge", "in-hospital", "prior")
    ):
        return (
            "No obvious leakage detected",
            "dictionary_confirmed",
            rec.evidence_source,
            "HIGH",
            f"Dictionary documents pre-discharge/admission availability ({rec.documented_timing or dict_entry.timing}).",
            "ELIGIBLE_FOR_STEP_03_CLINICAL_SCREENING",
        )

    # 6. Stable baseline demographics
    if rec.provisional_category == "Demographics" and any(k in norm for k in ("age", "gender", "sex")):
        return (
            "No obvious leakage detected",
            "dictionary_confirmed" if dict_entry else "heuristic_rule",
            rec.evidence_source,
            "HIGH" if dict_entry else "MEDIUM",
            "Baseline demographic attribute known at admission and discharge.",
            "ELIGIBLE_FOR_STEP_03_CLINICAL_SCREENING",
        )

    # 7. Clinical domains lacking confirmed measurement timing
    if rec.provisional_category in {
        "Demographics",
        "Vital signs",
        "Laboratory tests",
        "Cardiac function",
        "Clinical assessments",
        "Medical history",
        "Comorbidities",
        "Medication information",
        "Hospitalization information",
    }:
        return (
            "Timing verification required",
            "dictionary_confirmed" if dict_entry else "heuristic_rule",
            rec.evidence_source,
            "MEDIUM" if dict_entry else "LOW",
            f"Classified as {rec.provisional_category}, but exact measurement timing (admission vs peak vs pre-discharge vs post-discharge) is not explicitly confirmed in dictionary.",
            "VERIFY_MEASUREMENT_TIMING_BEFORE_STEP_03_INCLUSION",
        )

    # 8. Unresolved variables
    return (
        "Unresolved",
        "heuristic_rule",
        rec.evidence_source,
        "LOW",
        "Insufficient dictionary or semantic evidence to establish availability at hospital discharge.",
        "HOLD_PENDING_DOCUMENTATION_REVIEW",
    )


def audit_preliminary_leakage(
    schema_records: list[VariableSchemaRecord],
    dictionary_index: dict[str, Any],
    logger: RestrictedSafeLogger,
) -> dict[str, Any]:
    """Perform preliminary discharge-time leakage audit and synchronize schema records."""
    records: list[LeakageCandidateRecord] = []

    for rec in schema_records:
        dict_entry = (
            dictionary_index["by_exact"].get(rec.original_column_name)
            or dictionary_index["by_normalized"].get(rec.normalized_name)
        )
        cls_label, basis, ev_source, conf, rationale, action = _classify_variable_leakage(
            rec, dict_entry
        )
        rec.potential_leakage_status = cls_label
        records.append(
            LeakageCandidateRecord(
                table_name=rec.table_name,
                original_column_name=rec.original_column_name,
                normalized_name=rec.normalized_name,
                provisional_category=rec.provisional_category,
                variable_type=rec.inferred_data_type,
                documented_timing=rec.documented_timing or "UNDOCUMENTED",
                identifier_status=rec.potential_identifier_status,
                outcome_status=rec.outcome_status,
                preliminary_classification=cls_label,
                classification_basis=basis,
                evidence_source=ev_source,
                confidence_level=conf,
                rationale=rationale,
                step_03_action=action,
            )
        )

    summary = dict(Counter(r.preliminary_classification for r in records))
    logger.info(
        "STAGE",
        f"Stage I completed: classified {len(records)} variables relative to discharge prediction time.",
    )
    return {
        "leakage_records": records,
        "summary_by_classification": summary,
        "reference_prediction_time": "Hospital discharge (provisional)",
        "caveat": "Preliminary audit only; no predictor-target correlation, MI, or SHAP computed.",
    }
