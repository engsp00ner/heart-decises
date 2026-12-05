"""Stage G: Publication-supported clinical feature eligibility screening and approval register."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from cohort_definition.clinical_taxonomy import TaxonomyRule
from cohort_definition.config import Phase03Config
from cohort_definition.publication_evidence import (
    DOI_URL,
    PHYSIONET_URL,
    PublicationTimingEvidence,
    lookup_publication_evidence,
)
from dataset_inspection.dictionary_schema import DictionaryEntry, VariableSchemaRecord

ELIGIBLE_CONFIRMED = "ELIGIBLE_CONFIRMED"
ELIGIBLE_CONDITIONAL = "ELIGIBLE_CONDITIONAL"
EXCLUDED_IDENTIFIER = "EXCLUDED_IDENTIFIER"
EXCLUDED_OUTCOME = "EXCLUDED_OUTCOME"
EXCLUDED_TEMPORAL_LEAKAGE = "EXCLUDED_TEMPORAL_LEAKAGE"
EXCLUDED_OUTCOME_PROXY = "EXCLUDED_OUTCOME_PROXY"
EXCLUDED_UNAVAILABLE_AT_PREDICTION = "EXCLUDED_UNAVAILABLE_AT_PREDICTION"
EXCLUDED_STRUCTURAL_INDEX = "EXCLUDED_STRUCTURAL_INDEX"
HOLD_CLINICAL_VERIFICATION = "HOLD_CLINICAL_VERIFICATION"
HOLD_TIMING_VERIFICATION = "HOLD_TIMING_VERIFICATION"

VALID_ELIGIBILITY_STATUSES = (
    ELIGIBLE_CONFIRMED,
    ELIGIBLE_CONDITIONAL,
    EXCLUDED_IDENTIFIER,
    EXCLUDED_OUTCOME,
    EXCLUDED_TEMPORAL_LEAKAGE,
    EXCLUDED_OUTCOME_PROXY,
    EXCLUDED_UNAVAILABLE_AT_PREDICTION,
    EXCLUDED_STRUCTURAL_INDEX,
    HOLD_CLINICAL_VERIFICATION,
    HOLD_TIMING_VERIFICATION,
)

ADMISSIBLE_STATUSES = {ELIGIBLE_CONFIRMED, ELIGIBLE_CONDITIONAL}


@dataclass
class ClinicalFeatureInventoryRecord:
    """Complete Stage F & G clinical feature audit record with publication timing provenance."""

    original_column_name: str
    normalized_internal_name: str
    source_table: str
    dictionary_definition: str
    clinical_category: str
    clinical_meaning: str
    variable_type: str
    documented_unit: str
    documented_measurement_time: str
    publication_timing_window: str
    publication_evidence_citation: str
    publication_timing_statement: str
    earliest_supported_availability: str
    information_availability_at_prediction_time: str
    clinical_plausibility: str
    potential_leakage_mechanism: str
    identifier_or_outcome_status: str
    evidence_source: str
    evidence_confidence: str
    preliminary_eligibility: str
    phase_02_preliminary_discharge_diagnostic: str
    step_03_prediction_setting: str
    final_eligibility_recommendation: str
    inclusion_or_exclusion_rationale: str
    required_preprocessing_in_later_phases: str
    manual_clinical_review_status: str
    pct_missing: float
    is_completely_missing: bool
    is_constant_column: bool
    is_duplicate_copy: bool
    redundancy_group: str
    redundancy_note: str
    feature_set_assignment: str
    approval_status: str = "PENDING_CLINICAL_REVIEW"
    reviewer_id: str = ""
    review_timestamp: str = ""
    reviewer_notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize all required clinical inventory, publication evidence, and sign-off fields."""
        return {
            "original_column_name": self.original_column_name,
            "normalized_internal_name": self.normalized_internal_name,
            "source_table": self.source_table,
            "dictionary_definition": self.dictionary_definition,
            "clinical_category": self.clinical_category,
            "clinical_meaning": self.clinical_meaning,
            "variable_type": self.variable_type,
            "documented_unit": self.documented_unit,
            "documented_measurement_time": self.documented_measurement_time,
            "publication_timing_window": self.publication_timing_window,
            "publication_evidence_citation": self.publication_evidence_citation,
            "publication_timing_statement": self.publication_timing_statement,
            "earliest_supported_availability": self.earliest_supported_availability,
            "information_availability_at_prediction_time": self.information_availability_at_prediction_time,
            "clinical_plausibility": self.clinical_plausibility,
            "potential_leakage_mechanism": self.potential_leakage_mechanism,
            "identifier_or_outcome_status": self.identifier_or_outcome_status,
            "evidence_source": self.evidence_source,
            "evidence_confidence": self.evidence_confidence,
            "preliminary_eligibility": self.preliminary_eligibility,
            "phase_02_preliminary_discharge_diagnostic": self.phase_02_preliminary_discharge_diagnostic,
            "step_03_prediction_setting": self.step_03_prediction_setting,
            "final_eligibility_recommendation": self.final_eligibility_recommendation,
            "inclusion_or_exclusion_rationale": self.inclusion_or_exclusion_rationale,
            "required_preprocessing_in_later_phases": self.required_preprocessing_in_later_phases,
            "manual_clinical_review_status": self.manual_clinical_review_status,
            "pct_missing": round(self.pct_missing, 4),
            "is_completely_missing": self.is_completely_missing,
            "is_constant_column": self.is_constant_column,
            "is_duplicate_copy": self.is_duplicate_copy,
            "redundancy_group": self.redundancy_group,
            "redundancy_note": self.redundancy_note,
            "feature_set_assignment": self.feature_set_assignment,
            "approval_status": self.approval_status,
            "reviewer_id": self.reviewer_id,
            "review_timestamp": self.review_timestamp,
            "reviewer_notes": self.reviewer_notes,
        }


def _classify_plausibility(
    quality_flags: list[str],
    is_completely_missing: bool,
    is_constant: bool,
) -> str:
    if is_completely_missing:
        return "COMPLETELY_MISSING_100_PCT_UNOBSERVED"
    if any(f.startswith("POTENTIALLY_IMPOSSIBLE_CLINICAL_VALUE") for f in quality_flags):
        return "CONTAINS_IMPOSSIBLE_VALUES_REQUIRES_FOLD_SAFE_SANITIZATION"
    if any(f.startswith("MIXED_DATA_TYPES") for f in quality_flags):
        return "MIXED_NUMERIC_UNIT_TEXT_REQUIRES_PARSING"
    if any(f.startswith("UNDOCUMENTED_UNIT_CLINICAL_RANGE_SKIPPED") for f in quality_flags):
        return "UNIT_UNDOCUMENTED_PLAUSIBILITY_UNVERIFIED"
    if is_constant:
        return "ZERO_VARIANCE_OBSERVED_RETAIN_FOR_STEP_04_FOLD_CHECK"
    if any(f.startswith("STATISTICAL_EXTREME_VALUE") for f in quality_flags):
        return "HEAVY_TAILED_CLINICAL_DISTRIBUTION"
    return "PLAUSIBLE_OR_NO_HARD_ERROR_FLAGGED"


def _doc_timing_category(timing_str: str, def_str: str) -> str:
    combined = f"{timing_str} {def_str}".strip().lower()
    if not combined:
        return "UNDOCUMENTED"
    if any(
        p in combined
        for p in ("post-discharge", "post discharge", "after discharge", "follow-up", "followup")
    ):
        return "POST_DISCHARGE"
    if any(p in combined for p in ("at discharge", "on discharge", "upon discharge")):
        return "AT_DISCHARGE"
    if any(
        p in combined
        for p in ("echocardiograph", "during hospitalization", "during stay", "during hospital stay")
    ):
        return "DURING_STAY_UNSPECIFIED_HOUR"
    if any(p in combined for p in ("at admission", "on admission", "upon admission", "baseline")):
        return "AT_ADMISSION"
    if "in hospital" in combined or "in-hospital" in combined:
        return "IN_HOSPITAL_UNSPECIFIED_HOUR"
    return "DOCUMENTED_NO_EXPLICIT_TIMESTAMP"


def evaluate_feature_eligibility(
    *,
    schema_rec: VariableSchemaRecord,
    dict_entry: DictionaryEntry | None,
    taxonomy_rule: TaxonomyRule,
    pct_missing: float,
    is_completely_missing: bool,
    is_blank_index: bool,
    is_duplicate_copy: bool,
    is_constant: bool,
    quality_flags: list[str],
    redundancy_group: str,
    redundancy_note: str,
    config: Phase03Config,
) -> ClinicalFeatureInventoryRecord:
    """Evaluate variable eligibility using variable-level publication evidence and explicit dictionary overrides."""
    orig = schema_rec.original_column_name
    norm = schema_rec.normalized_name
    dict_matched = dict_entry is not None
    dict_def = dict_entry.definition if dict_entry and dict_entry.definition else "UNDOCUMENTED"
    doc_unit = dict_entry.unit if dict_entry and dict_entry.unit else "UNDOCUMENTED"
    raw_timing = (schema_rec.documented_timing or (dict_entry.timing if dict_entry else "")).strip()
    doc_timing_display = raw_timing if raw_timing else "UNDOCUMENTED"
    timing_class = _doc_timing_category(raw_timing, dict_entry.definition if dict_entry else "")

    pub_ev: PublicationTimingEvidence | None = lookup_publication_evidence(orig)
    category = (
        pub_ev.clinical_category_override
        if (pub_ev is not None and pub_ev.clinical_category_override)
        else taxonomy_rule.category
    )
    meaning = pub_ev.clinical_meaning if pub_ev is not None else taxonomy_rule.meaning_template
    pub_citation = (
        f"{pub_ev.evidence_source} ({pub_ev.publication_section}; {DOI_URL})"
        if pub_ev is not None
        else f"NO_PUBLICATION_EVIDENCE_MATCH ({PHYSIONET_URL})"
    )
    pub_stmt = (
        pub_ev.supporting_timing_statement
        if pub_ev is not None
        else "No variable-level timing evidence matched in Zhang et al. (2021) or PhysioNet v1.3."
    )

    id_or_outcome = f"id={schema_rec.potential_identifier_status}; outcome={schema_rec.outcome_status}"
    plausibility = _classify_plausibility(quality_flags, is_completely_missing, is_constant)
    p2_diag = schema_rec.potential_leakage_status
    step03_setting = config.endpoint.proposed_prediction_time

    flag_code = taxonomy_rule.requires_landmark_or_hold
    is_target = orig == config.endpoint.target_column

    # 1. Hard structural, identifier, outcome, proxy, and dictionary discharge/post-discharge overrides
    if is_blank_index or flag_code == "EXCLUDE_INDEX":
        status = EXCLUDED_STRUCTURAL_INDEX
        pub_window = "UNRESOLVED_TIMING"
        earliest = "Structural index or cohort screening column"
        avail = "EXCLUDED_NOT_A_CLINICAL_CONCEPT"
        leak_mech = "Row-order index or internal cohort screening flag."
        ev_src = "1_OFFICIAL_VARIABLE_DEFINITION" if dict_matched else "6_HEURISTIC_INFERENCE"
        ev_conf = "HIGH"
        rationale = "Blank, unnamed, or structural index column prohibited from modeling."
        review_status = "AUTO_EXCLUDED_APPROVED_BY_POLICY"
        fs_assign = "EXCLUDED"
    elif flag_code == "EXCLUDE_ID":
        status = EXCLUDED_IDENTIFIER
        pub_window = pub_ev.documented_measurement_window if pub_ev else "PRE_ADMISSION_HISTORY"
        earliest = "Record identifier / quasi-identifier"
        avail = "PROHIBITED_IDENTIFIER"
        leak_mech = "Direct patient/episode ID or raw calendar date risks memorization and split leakage."
        ev_src = "1_OFFICIAL_VARIABLE_DEFINITION" if dict_matched else "2_ORIGINAL_DATASET_PUBLICATION"
        ev_conf = "HIGH"
        rationale = "Identifier or quasi-identifier column; retain patient ID strictly for grouping."
        review_status = "AUTO_EXCLUDED_APPROVED_BY_POLICY"
        fs_assign = "EXCLUDED"
    elif is_target or flag_code == "EXCLUDE_OUTCOME":
        status = EXCLUDED_OUTCOME
        pub_window = "POST_DISCHARGE"
        earliest = "Post-prediction clinical endpoint"
        avail = "PROHIBITED_OUTCOME"
        leak_mech = "Target, competing mortality, secondary outcome, or hospitalization outcome."
        ev_src = "1_OFFICIAL_VARIABLE_DEFINITION" if dict_matched else "2_ORIGINAL_DATASET_PUBLICATION"
        ev_conf = "HIGH"
        rationale = "Outcome variable strictly excluded from predictor matrices."
        review_status = "AUTO_EXCLUDED_APPROVED_BY_POLICY"
        fs_assign = "EXCLUDED"
    elif flag_code == "EXCLUDE_PROXY":
        status = EXCLUDED_OUTCOME_PROXY
        pub_window = "AT_DISCHARGE"
        earliest = "Hospital discharge"
        avail = "NO_DISCHARGE_PROXY"
        leak_mech = "Discharge destination encodes death/transfer disposition unavailable during baseline assessment."
        ev_src = "3_EXPLICIT_MEASUREMENT_TIME_DOCUMENTATION" if dict_matched else "2_ORIGINAL_DATASET_PUBLICATION"
        ev_conf = "HIGH"
        rationale = "Discharge disposition acts as an outcome proxy and temporal leak."
        review_status = "AUTO_EXCLUDED_APPROVED_BY_POLICY"
        fs_assign = "EXCLUDED"
    elif flag_code == "EXCLUDE_LEAKAGE" or timing_class in {"AT_DISCHARGE", "POST_DISCHARGE"}:
        status = EXCLUDED_TEMPORAL_LEAKAGE
        pub_window = "POST_DISCHARGE" if timing_class == "POST_DISCHARGE" else "AT_DISCHARGE"
        earliest = "Hospital discharge or post-discharge follow-up"
        avail = "NO_FUTURE_INFORMATION"
        leak_mech = "Explicit dictionary or publication timing places measurement at/after discharge."
        ev_src = (
            "3_EXPLICIT_MEASUREMENT_TIME_DOCUMENTATION"
            if timing_class in {"AT_DISCHARGE", "POST_DISCHARGE"}
            else "2_ORIGINAL_DATASET_PUBLICATION"
        )
        ev_conf = "HIGH"
        rationale = "Explicit discharge or post-discharge timing overrides lower-level evidence; barred from predictors."
        review_status = "AUTO_EXCLUDED_APPROVED_BY_POLICY"
        fs_assign = "EXCLUDED"
    elif is_duplicate_copy:
        status = HOLD_CLINICAL_VERIFICATION
        pub_window = "UNRESOLVED_TIMING"
        earliest = "Duplicate column copy"
        avail = "DUPLICATE_UNVERIFIED"
        leak_mech = "Exact duplicate value sequence of another clinical column."
        ev_src = "5_CLINICAL_INTERPRETATION"
        ev_conf = "MEDIUM"
        rationale = "Exact duplicate column copy detected; verify and exclude redundant copy."
        review_status = "REQUIRES_CLINICAL_REVIEW"
        fs_assign = "HELD_EXCLUDED_FROM_ALL_FS"
    # 2. Variable-level publication evidence matching (Zhang et al. 2021 / PhysioNet v1.3)
    elif pub_ev is not None:
        pub_window = pub_ev.documented_measurement_window
        earliest = pub_ev.earliest_justified_availability
        ev_src = "2_ORIGINAL_DATASET_PUBLICATION"
        ev_conf = pub_ev.evidence_confidence
        status = pub_ev.eligibility_decision
        rationale = pub_ev.scientific_rationale

        if pub_ev.feature_set_scope == "FS_A_AND_FS_B":
            avail = "YES_ADMISSION_HISTORY_OR_FRONT_SHEET"
            leak_mech = "No temporal leakage detected; front-sheet demographic or admission-note chronic history."
            review_status = "RECOMMENDED_INCLUDE_FS_A_AND_B_PENDING_SIGNOFF"
            fs_assign = "FS_A_AND_FS_B"
        elif pub_ev.feature_set_scope == "FS_B_MAIN":
            avail = "YES_ADMISSION_DAY_OR_DAY_ONE_LAB"
            leak_mech = (
                "Calendar admission-day / day-one laboratory window supported by publication; "
                "does not guarantee hour-zero triage availability."
            )
            review_status = "RECOMMENDED_INCLUDE_FS_B_MAIN_PENDING_SIGNOFF"
            fs_assign = "FS_B_ADMISSION_DAY_MAIN"
        elif pub_ev.feature_set_scope == "FS_C_HELD":
            avail = "IN_HOSPITAL_UNSPECIFIED_HOLD"
            leak_mech = (
                "Inpatient imaging, supportive therapy, or acute complication lacks guaranteed Day 1 "
                "or pre-event timing; risks reverse causality or treatment leakage."
            )
            review_status = "HELD_CONDITIONAL_FS_C_SENSITIVITY_ONLY"
            fs_assign = "FS_C_CONDITIONAL_SENSITIVITY_HELD"
        else:
            avail = "UNVERIFIED_HOLD"
            leak_mech = pub_ev.supporting_timing_statement
            review_status = "REQUIRES_TIMING_VERIFICATION"
            fs_assign = "HELD_EXCLUDED_FROM_ALL_FS"
    # 3. Non-registry columns: strict protection (never admit undocumented or unverified columns automatically)
    elif not dict_matched:
        status = HOLD_CLINICAL_VERIFICATION
        pub_window = "UNRESOLVED_TIMING"
        earliest = "UNVERIFIED_MISSING_DICTIONARY_ENTRY"
        avail = "UNVERIFIED"
        leak_mech = "Absent from both data dictionary and publication variable registry."
        ev_src = "6_HEURISTIC_INFERENCE"
        ev_conf = "LOW"
        rationale = "Undocumented variable; heuristic naming cannot admit variables into FS-A or FS-B."
        review_status = "REQUIRES_CLINICAL_DICTIONARY_VERIFICATION"
        fs_assign = "HELD_EXCLUDED_FROM_ALL_FS"
    elif category == "Unresolved clinical variables":
        status = HOLD_CLINICAL_VERIFICATION
        pub_window = "UNRESOLVED_TIMING"
        earliest = "UNVERIFIED"
        avail = "UNVERIFIED"
        leak_mech = "Clinical domain and measurement timing unresolved."
        ev_src = "5_CLINICAL_INTERPRETATION"
        ev_conf = "LOW"
        rationale = "Unresolved clinical category/timing; barred from FS-A and FS-B."
        review_status = "REQUIRES_CLINICAL_REVIEW"
        fs_assign = "HELD_EXCLUDED_FROM_ALL_FS"
    elif timing_class == "DURING_STAY_UNSPECIFIED_HOUR" or flag_code == "HOLD_TIMING":
        status = HOLD_TIMING_VERIFICATION
        pub_window = "IN_HOSPITAL_UNSPECIFIED"
        earliest = "During hospitalization (unconfirmed Day 1 baseline timing)"
        avail = "UNCONFIRMED_INPATIENT"
        leak_mech = "In-hospital timing unconfirmed relative to baseline assessment window."
        ev_src = "3_EXPLICIT_MEASUREMENT_TIME_DOCUMENTATION" if timing_class == "DURING_STAY_UNSPECIFIED_HOUR" else "4_VERIFIED_CLINICAL_WORKFLOW"
        ev_conf = "MEDIUM"
        rationale = "Unverified inpatient timing; held out of primary FS-A and FS-B."
        review_status = "REQUIRES_TIMING_VERIFICATION"
        fs_assign = "FS_C_CONDITIONAL_SENSITIVITY_HELD"
    elif timing_class == "AT_ADMISSION" and taxonomy_rule.admission_workflow_plausible:
        status = ELIGIBLE_CONFIRMED
        pub_window = "ADMISSION_DAY_MEASUREMENT"
        earliest = "Documented at admission in local data dictionary"
        avail = "YES_DICTIONARY_CONFIRMED_ADMISSION"
        leak_mech = "Explicit dictionary admission timing; no discharge leakage detected."
        ev_src = "3_EXPLICIT_MEASUREMENT_TIME_DOCUMENTATION"
        ev_conf = "HIGH"
        rationale = "Dictionary explicitly documents admission measurement timing."
        review_status = "RECOMMENDED_INCLUDE_FS_B_MAIN_PENDING_SIGNOFF"
        fs_assign = "FS_B_ADMISSION_DAY_MAIN"
    elif taxonomy_rule.admission_workflow_plausible:
        status = ELIGIBLE_CONDITIONAL
        pub_window = "UNRESOLVED_TIMING"
        earliest = "Unconfirmed in publication registry; dictionary lacks explicit timing"
        avail = "CONDITIONAL_PENDING_APPROVAL"
        leak_mech = (
            "Dictionary matched without explicit timing and absent from variable-level publication registry; "
            "must NOT enter primary predictor matrix without explicit clinical sign-off."
        )
        ev_src = "5_CLINICAL_INTERPRETATION"
        ev_conf = "LOW"
        rationale = "Conditionally eligible pending explicit measurement timing sign-off; barred from unapproved primary modeling."
        review_status = "CONDITIONAL_REQUIRES_RESEARCHER_APPROVAL"
        fs_assign = "FS_C_CONDITIONAL_SENSITIVITY_HELD"
    else:
        status = HOLD_TIMING_VERIFICATION
        pub_window = "UNRESOLVED_TIMING"
        earliest = "UNVERIFIED"
        avail = "UNVERIFIED"
        leak_mech = "Admission-day availability unsupported."
        ev_src = "4_VERIFIED_CLINICAL_WORKFLOW"
        ev_conf = "MEDIUM"
        rationale = "Held pending timing verification."
        review_status = "REQUIRES_TIMING_VERIFICATION"
        fs_assign = "HELD_EXCLUDED_FROM_ALL_FS"

    preproc = taxonomy_rule.default_preprocessing
    if is_completely_missing and status in ADMISSIBLE_STATUSES:
        preproc += " | STAGE K NOTE: 100% missing in source table; handle inside Step 04 training folds."
    if is_constant and status in ADMISSIBLE_STATUSES:
        preproc += " | STAGE K NOTE: Zero variance observed; inspect inside Step 04 training folds."
    if redundancy_group != "NONE":
        preproc += f" | REDUNDANCY GROUP ({redundancy_group}): {redundancy_note}"

    return ClinicalFeatureInventoryRecord(
        original_column_name=orig,
        normalized_internal_name=norm,
        source_table=schema_rec.table_name,
        dictionary_definition=dict_def,
        clinical_category=category,
        clinical_meaning=meaning,
        variable_type=schema_rec.inferred_data_type,
        documented_unit=doc_unit,
        documented_measurement_time=doc_timing_display,
        publication_timing_window=pub_window,
        publication_evidence_citation=pub_citation,
        publication_timing_statement=pub_stmt,
        earliest_supported_availability=earliest,
        information_availability_at_prediction_time=avail,
        clinical_plausibility=plausibility,
        potential_leakage_mechanism=leak_mech,
        identifier_or_outcome_status=id_or_outcome,
        evidence_source=ev_src,
        evidence_confidence=ev_conf,
        preliminary_eligibility=p2_diag,
        phase_02_preliminary_discharge_diagnostic=p2_diag,
        step_03_prediction_setting=step03_setting,
        final_eligibility_recommendation=status,
        inclusion_or_exclusion_rationale=rationale,
        required_preprocessing_in_later_phases=preproc,
        manual_clinical_review_status=review_status,
        pct_missing=pct_missing,
        is_completely_missing=is_completely_missing,
        is_constant_column=is_constant,
        is_duplicate_copy=is_duplicate_copy,
        redundancy_group=redundancy_group,
        redundancy_note=redundancy_note,
        feature_set_assignment=fs_assign,
    )
