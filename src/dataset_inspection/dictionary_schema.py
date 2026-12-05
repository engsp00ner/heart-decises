"""Stage D: Data dictionary parsing, variable schema profiling, and clinical categorization."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from dataset_inspection.config import InspectionConfig
from dataset_inspection.governance import RestrictedSafeLogger
from dataset_inspection.inventory import LoadedTable

PROVISIONAL_CLINICAL_CATEGORIES = (
    "Demographics",
    "Vital signs",
    "Laboratory tests",
    "Cardiac function",
    "Clinical assessments",
    "Medical history",
    "Comorbidities",
    "Medication information",
    "Hospitalization information",
    "Discharge information",
    "Outcome variables",
    "Follow-up variables",
    "Identifiers",
    "Unknown or unresolved",
)

_INTEGER_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")
_DATE_RE = re.compile(
    r"^(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?$"
)

# Timing qualifiers stripped prior to category matching so "measured at admission" does not
# misclassify labs/vitals/assessments as "Hospitalization information".
_TIMING_QUALIFIER_RE = re.compile(
    r"\b(?:at|on|upon|during|from|since|after|before)\s+(?:hospital\s+)?"
    r"(?:admission|discharge|hospitalization|stay|visit)\b",
    flags=re.IGNORECASE,
)

# Common clinical measurement units embedded in dictionary definition strings.
_EMBEDDED_UNIT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b10\s*\^?\s*9\s*/\s*l\b", re.IGNORECASE), "10^9/L"),
    (re.compile(r"\b10\s*\^?\s*12\s*/\s*l\b", re.IGNORECASE), "10^12/L"),
    (re.compile(r"\bkg\s*/\s*m\s*(?:\^?2|²)\b", re.IGNORECASE), "kg/m2"),
    (re.compile(r"\b(?:umol|μmol|µmol)\s*/\s*l\b", re.IGNORECASE), "umol/L"),
    (re.compile(r"\bmmol\s*/\s*l\b", re.IGNORECASE), "mmol/L"),
    (re.compile(r"\bmg\s*/\s*dl\b", re.IGNORECASE), "mg/dL"),
    (re.compile(r"\bg\s*/\s*dl\b", re.IGNORECASE), "g/dL"),
    (re.compile(r"\bg\s*/\s*l\b", re.IGNORECASE), "g/L"),
    (re.compile(r"\bpg\s*/\s*ml\b", re.IGNORECASE), "pg/mL"),
    (re.compile(r"\bng\s*/\s*ml\b", re.IGNORECASE), "ng/mL"),
    (re.compile(r"\biu\s*/\s*l\b", re.IGNORECASE), "IU/L"),
    (re.compile(r"\bu\s*/\s*l\b", re.IGNORECASE), "U/L"),
    (re.compile(r"\bmmhg\b", re.IGNORECASE), "mmHg"),
    (re.compile(r"\b(?:bpm|beats\s*/\s*min|beats per minute)\b", re.IGNORECASE), "bpm"),
    (re.compile(r"\b(?:°c|deg\s*c|celsius)\b", re.IGNORECASE), "°C"),
    (re.compile(r"\bkpa\b", re.IGNORECASE), "kPa"),
    (re.compile(r"\bfl\b", re.IGNORECASE), "fL"),
    (re.compile(r"\b(?:years?|yrs?)\b", re.IGNORECASE), "years"),
    (re.compile(r"\bdays?\b", re.IGNORECASE), "days"),
    (re.compile(r"\bseconds?\b", re.IGNORECASE), "seconds"),
    (re.compile(r"(?:\bpercent\b|%)", re.IGNORECASE), "%"),
)


@dataclass
class DictionaryEntry:
    """Normalized entry extracted from a local data dictionary table."""

    variable_name: str
    normalized_name: str
    definition: str = ""
    unit: str = ""
    timing: str = ""
    documented_encoding: str = ""
    documented_category: str = ""
    source_table: str = ""
    unit_source: str = ""
    timing_source: str = ""


@dataclass
class VariableSchemaRecord:
    """Comprehensive schema and dictionary audit record for a single clinical column."""

    table_name: str
    original_column_name: str
    internal_column_name: str
    normalized_name: str
    column_index: int
    dictionary_matched: bool
    dictionary_match_type: str
    dictionary_definition: str
    raw_dtype_profile: str
    inferred_data_type: str
    n_total: int
    n_non_missing: int
    n_missing: int
    pct_missing: float
    n_distinct_values: int
    numeric_parse_success_rate: float
    potential_categorical_or_ordinal: str
    potential_identifier_status: str
    documented_unit: str
    documented_timing: str
    documented_encoding: str
    provisional_category: str
    classification_source: str
    outcome_status: str
    potential_leakage_status: str
    evidence_source: str
    confidence_level: str
    step_03_eligibility_status: str
    validation_warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize schema record including the 8 separated audit dimensions."""
        return {
            "table_name": self.table_name,
            "original_column_name": self.original_column_name,
            "internal_column_name": self.internal_column_name,
            "normalized_name": self.normalized_name,
            "column_index": self.column_index,
            "dictionary_matched": self.dictionary_matched,
            "dictionary_match_type": self.dictionary_match_type,
            "dictionary_definition": self.dictionary_definition,
            "raw_dtype_profile": self.raw_dtype_profile,
            "inferred_data_type": self.inferred_data_type,
            "variable_type": self.inferred_data_type,
            "n_total": self.n_total,
            "n_non_missing": self.n_non_missing,
            "n_missing": self.n_missing,
            "pct_missing": round(self.pct_missing, 4),
            "n_distinct_values": self.n_distinct_values,
            "numeric_parse_success_rate": round(self.numeric_parse_success_rate, 4),
            "potential_categorical_or_ordinal": self.potential_categorical_or_ordinal,
            "potential_identifier_status": self.potential_identifier_status,
            "identifier_status": self.potential_identifier_status,
            "documented_unit": self.documented_unit,
            "documented_timing": self.documented_timing,
            "documented_measurement_timing": self.documented_timing,
            "documented_encoding": self.documented_encoding,
            "provisional_category": self.provisional_category,
            "clinical_category": self.provisional_category,
            "classification_source": self.classification_source,
            "outcome_status": self.outcome_status,
            "potential_leakage_status": self.potential_leakage_status,
            "evidence_source": self.evidence_source,
            "confidence_level": self.confidence_level,
            "step_03_eligibility_status": self.step_03_eligibility_status,
            "validation_warnings": "; ".join(self.validation_warnings),
        }


def normalize_identifier_name(name: str) -> str:
    """Normalize arbitrary column headers to lowercase underscore form."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return cleaned or "unnamed_column"


def _find_dict_col(col_names: list[str], candidates: tuple[str, ...]) -> str | None:
    """Locate a dictionary metadata column by normalized header aliases."""
    norm_map = {normalize_identifier_name(c): c for c in col_names}
    for cand in candidates:
        if cand in norm_map:
            return norm_map[cand]
    for norm, orig in norm_map.items():
        if any(cand in norm for cand in candidates):
            return orig
    return None


def _extract_unit_from_definition(definition: str) -> str:
    """Extract clinical measurement unit from a dictionary definition if present."""
    if not definition.strip():
        return ""
    for pattern, normalized_unit in _EMBEDDED_UNIT_PATTERNS:
        if pattern.search(definition):
            return normalized_unit
    return ""


def _extract_timing_from_definition(definition: str) -> str:
    """Extract documented measurement timing from a dictionary definition if stated."""
    low = definition.strip().lower()
    if not low:
        return ""
    if any(p in low for p in ("at admission", "on admission", "upon admission", "baseline")):
        return "At admission (extracted from dictionary definition)"
    if any(p in low for p in ("at discharge", "on discharge", "upon discharge")):
        return "At discharge (extracted from dictionary definition)"
    if any(p in low for p in ("during hospitalization", "during stay", "during hospital stay", "in-hospital")):
        return "During hospitalization (extracted from dictionary definition)"
    if any(
        p in low
        for p in (
            "after discharge",
            "post-discharge",
            "post discharge",
            "follow-up",
            "followup",
            "within 28 days",
            "within 3 months",
            "within 6 months",
            "days from admission",
        )
    ):
        return "Follow-up / post-index timing (extracted from dictionary definition)"
    return ""


def parse_data_dictionaries(loaded_tables: list[LoadedTable]) -> dict[str, Any]:
    """Extract variable definitions, units, encodings, and timing from dictionary tables."""
    dict_tables = [t for t in loaded_tables if t.role == "data_dictionary" and t.row_count > 0]
    by_exact: dict[str, DictionaryEntry] = {}
    by_normalized: dict[str, DictionaryEntry] = {}
    entries: list[DictionaryEntry] = []

    for table in dict_tables:
        cols = list(table.df.columns)
        var_col = _find_dict_col(
            cols,
            ("variable", "variable_name", "column", "column_name", "field", "feature", "name"),
        )
        def_col = _find_dict_col(
            cols,
            ("definition", "description", "meaning", "label", "details", "explanation"),
        )
        unit_col = _find_dict_col(cols, ("unit", "units", "measurement_unit"))
        timing_col = _find_dict_col(cols, ("timing", "time", "availability", "collection_time"))
        enc_col = _find_dict_col(cols, ("encoding", "coding", "values", "levels", "format"))
        cat_col = _find_dict_col(cols, ("category", "domain", "group", "type"))

        if var_col is None:
            continue

        for _, row in table.df.iterrows():
            var_name = str(row.get(var_col, "")).strip()
            if not var_name:
                continue
            norm = normalize_identifier_name(var_name)
            definition = str(row.get(def_col, "")).strip() if def_col else ""
            raw_unit = str(row.get(unit_col, "")).strip() if unit_col else ""
            raw_timing = str(row.get(timing_col, "")).strip() if timing_col else ""

            if raw_unit:
                unit_val = raw_unit
                unit_src = "dictionary_unit_column"
            else:
                unit_val = _extract_unit_from_definition(definition)
                unit_src = "dictionary_definition_extracted" if unit_val else ""

            if raw_timing:
                timing_val = raw_timing
                timing_src = "dictionary_timing_column"
            else:
                timing_val = _extract_timing_from_definition(definition)
                timing_src = "dictionary_definition_extracted" if timing_val else ""

            entry = DictionaryEntry(
                variable_name=var_name,
                normalized_name=norm,
                definition=definition,
                unit=unit_val,
                timing=timing_val,
                documented_encoding=str(row.get(enc_col, "")).strip() if enc_col else "",
                documented_category=str(row.get(cat_col, "")).strip() if cat_col else "",
                source_table=table.table_name,
                unit_source=unit_src,
                timing_source=timing_src,
            )
            entries.append(entry)
            by_exact.setdefault(var_name, entry)
            by_exact.setdefault(var_name.lower(), entry)
            by_normalized.setdefault(norm, entry)

    return {
        "dictionary_tables_count": len(dict_tables),
        "dictionary_entries_count": len(entries),
        "by_exact": by_exact,
        "by_normalized": by_normalized,
        "entries": entries,
    }


def _match_text_category(raw_text: str, *, is_definition: bool = False) -> str | None:
    """Map dictionary category or definition text onto the 14 provisional clinical categories."""
    if not raw_text.strip():
        return None

    raw_low = raw_text.strip().lower()

    # 1. Explicit patient/episode identifiers
    if re.search(
        r"\b(?:patient\s+unique\s+id|unique\s+patient\s+id|unique\s+id|identifier|identifiers|mrn)\b",
        raw_low,
    ) or (not is_definition and re.search(r"\bid\b", raw_low)):
        return "Identifiers"

    # 2. Event timing / follow-up tracking (checked on unstripped text so "from admission" is kept)
    if any(
        kw in raw_low
        for kw in (
            "days from admission to readmission",
            "days from admission to death",
            "time to emergency",
            "time to readmission",
            "time to death",
            "follow-up",
            "followup",
            "telephone follow",
        )
    ):
        return "Follow-up variables"

    # 3. Outcomes (readmission, mortality, in-hospital outcome, ED return)
    if any(
        kw in raw_low
        for kw in (
            "re-admission within",
            "readmission within",
            "death within",
            "mortality",
            "outcome during hospitalization",
            "vital status during",
            "return to emergency department",
            "outcome variable",
            "endpoint",
        )
    ) or (not is_definition and any(kw in raw_low for kw in ("outcome", "readmission", "death"))):
        return "Outcome variables"

    # 4. Discharge information (destination, discharge department, length of stay / discharge day)
    if any(
        kw in raw_low
        for kw in (
            "destination discharge",
            "discharge destination",
            "department at hospital discharge",
            "discharge department",
            "length of hospital stay",
            "length of stay",
            "days from admission to discharge",
            "discharge information",
        )
    ) or (not is_definition and "discharge" in raw_low):
        return "Discharge information"

    # 5. Hospitalization administrative information (ward, admission way/route, prior visits, date)
    if any(
        kw in raw_low
        for kw in (
            "admission ward",
            "admission way",
            "route of admission",
            "hospital admission calendar date",
            "admission date",
            "number of hospital visits",
            "prior visits",
            "visit times",
            "hospitalization information",
            "hospitalization cost",
            "ward admitted",
        )
    ):
        return "Hospitalization information"

    # Strip timing qualifiers before checking clinical/biomarker/comorbidity terms
    low = " ".join(_TIMING_QUALIFIER_RE.sub(" ", raw_low).split()) if is_definition else raw_low

    # 6. Medications
    if any(
        kw in low
        for kw in (
            "medication",
            "drug",
            "prescription",
            "therapy",
            "beta-blocker",
            "beta blocker",
            "diuretic",
            "vasodilator",
            "inotrope",
            "ace inhibitor",
            "statin",
        )
    ):
        return "Medication information"

    # 7. Comorbidities (MUST precede Laboratory tests & Cardiac function so liver.disease /
    # congestive.heart.failure / leukemia / renal disease are never misrouted)
    if any(
        kw in low
        for kw in (
            "comorbid",
            "charlson",
            "liver disease",
            "renal disease",
            "kidney disease",
            "chronic kidney",
            "myocardial infarction",
            "congestive heart failure",
            "peripheral vascular",
            "cerebrovascular",
            "dementia",
            "copd",
            "chronic obstructive pulmonary",
            "connective tissue",
            "peptic ulcer",
            "diabetes",
            "hemiplegia",
            "leukemia",
            "lymphoma",
            "solid tumor",
            "malignancy",
            "tumor",
            "hypertension",
            "atrial fibrillation",
            "aids",
            "hiv",
        )
    ):
        return "Comorbidities"

    # 8. Medical history
    if any(kw in low for kw in ("medical history", "history of", "previous ", "prior ", "smoking", "alcohol")):
        return "Medical history"

    # 9. Cardiac function (echo, NYHA, Killip, LVEF, ECG, heart failure classification)
    if any(
        kw in low
        for kw in (
            "cardiac function",
            "ejection fraction",
            "lvef",
            "echocardiograph",
            "nyha",
            "killip",
            "left ventricular",
            "type of heart failure",
            "electrocardiogram",
            "ecg",
        )
    ):
        return "Cardiac function"

    # 10. Vital signs
    if any(
        kw in low
        for kw in (
            "vital sign",
            "blood pressure",
            "heart rate",
            "pulse",
            "body temperature",
            "respiratory rate",
            "respiration",
            "pulse oximetry",
            "spo2",
            "mean arterial pressure",
        )
    ):
        return "Vital signs"

    # 11. Laboratory tests (hematology, coagulation, chemistry, liver enzymes, biomarkers, ABG)
    if any(
        kw in low
        for kw in (
            "laboratory",
            "serum ",
            "plasma ",
            "blood cell",
            "white blood",
            "red blood",
            "hemoglobin",
            "hematocrit",
            "platelet",
            "neutrophil",
            "lymphocyte",
            "monocyte",
            "eosinophil",
            "basophil",
            "prothrombin",
            "thrombin",
            "fibrinogen",
            "d-dimer",
            "creatinine",
            "urea",
            "uric acid",
            "cystatin",
            "glomerular filtration",
            "sodium",
            "potassium",
            "chloride",
            "calcium",
            "magnesium",
            "phosphorus",
            "bicarbonate",
            "albumin",
            "globulin",
            "bilirubin",
            "aminotransferase",
            "transaminase",
            "alkaline phosphatase",
            "glutamyl",
            "lactate dehydrogenase",
            "cholinesterase",
            "natriuretic peptide",
            "bnp",
            "troponin",
            "creatine kinase",
            "glucose",
            "cholesterol",
            "triglyceride",
            "lipoprotein",
            "c-reactive protein",
            "procalcitonin",
            "arterial blood",
            "lactate",
            "biomarker",
            "electrolyte",
            "coagulation",
        )
    ):
        return "Laboratory tests"

    # 12. Clinical assessments
    if any(
        kw in low
        for kw in (
            "clinical assessment",
            "glasgow",
            "consciousness",
            "edema",
            "rales",
            "orthopnea",
            "dyspnea",
            "symptom",
            "physical exam",
            "frailty",
        )
    ):
        return "Clinical assessments"

    # 13. Demographics
    if any(
        kw in low
        for kw in (
            "demograph",
            "patient age",
            "biological sex",
            "gender",
            "body mass index",
            "height",
            "weight",
            "occupation",
            "marital",
            "ethnicity",
        )
    ):
        return "Demographics"

    return None


def _classify_by_column_name(norm_name: str, table_role: str) -> str:
    """Fallback heuristic categorization strictly from column name and table role."""
    if table_role == "medication_table":
        if any(
            kw in norm_name
            for kw in ("inpatient", "patient", "subject", "hadm", "visit", "encounter", "record_id")
        ) or norm_name == "id":
            return "Identifiers"
        return "Medication information"

    if norm_name in {
        "id",
        "inpatient_number",
        "patient_id",
        "subject_id",
        "hadm_id",
        "stay_id",
        "visit_id",
        "admission_id",
        "mrn",
    } or (
        norm_name.endswith(("_id", "_number", "_no"))
        and any(k in norm_name for k in ("patient", "inpatient", "subject", "visit", "admission", "record", "case", "hadm"))
    ):
        return "Identifiers"

    if any(
        kw in norm_name
        for kw in (
            "readmission_time",
            "re_admission_time",
            "death_time",
            "time_to_emergency",
            "time_to_readmission",
            "time_to_death",
            "follow_up",
            "followup",
            "phone_call",
            "contact_status",
        )
    ):
        return "Follow-up variables"

    if any(
        kw in norm_name
        for kw in ("readmission", "re_admission", "mortality", "death", "outcome", "survival", "expired", "return_to_emergency")
    ):
        return "Outcome variables"

    if any(kw in norm_name for kw in ("discharge", "destination_discharge", "destinationdischarge", "leaving", "length_of_stay", "los")):
        return "Discharge information"

    if any(
        kw in norm_name
        for kw in ("admission_way", "admission_ward", "admission_date", "visit_times", "ward", "department", "hospitalization")
    ):
        return "Hospitalization information"

    if any(
        kw in norm_name
        for kw in (
            "drug",
            "medication",
            "med_",
            "beta_blocker",
            "betablocker",
            "diuretic",
            "acei",
            "arb",
            "statin",
            "digoxin",
            "inotrope",
            "vasodilator",
            "spironolactone",
            "furosemide",
            "aspirin",
        )
    ):
        return "Medication information"

    if any(
        kw in norm_name
        for kw in (
            "diabetes",
            "hypertension",
            "ckd",
            "chronic_kidney",
            "renal_disease",
            "copd",
            "stroke",
            "cerebrovascular",
            "peripheral_vascular",
            "myocardial_infarction",
            "congestive_heart_failure",
            "connective_tissue",
            "peptic_ulcer",
            "dementia",
            "hemiplegia",
            "leukemia",
            "lymphoma",
            "solid_tumor",
            "aids",
            "atrial_fibrillation",
            "charlson",
            "cci",
            "comorbid",
            "malignancy",
            "tumor",
            "liver_disease",
        )
    ):
        return "Comorbidities"

    if any(kw in norm_name for kw in ("history", "previous", "prior", "smoking", "alcohol")):
        return "Medical history"

    if any(
        kw in norm_name
        for kw in (
            "lvef",
            "ejection_fraction",
            "nyha",
            "killip",
            "echocardiograph",
            "left_ventricular",
            "cardiac_function",
            "type_of_heart_failure",
            "heart_failure_type",
        )
    ):
        return "Cardiac function"

    if any(
        kw in norm_name
        for kw in (
            "heart_rate",
            "pulse",
            "systolic",
            "diastolic",
            "blood_pressure",
            "sbp",
            "dbp",
            "temperature",
            "respiration",
            "respiratory_rate",
            "spo2",
            "oxygen_saturation",
            "map",
        )
    ):
        return "Vital signs"

    if any(
        kw in norm_name
        for kw in (
            "creatinine",
            "urea",
            "bun",
            "sodium",
            "potassium",
            "chloride",
            "calcium",
            "magnesium",
            "phosphorus",
            "hemoglobin",
            "hematocrit",
            "platelet",
            "wbc",
            "white_blood",
            "rbc",
            "red_blood",
            "neutrophil",
            "lymphocyte",
            "monocyte",
            "eosinophil",
            "basophil",
            "prothrombin",
            "aptt",
            "inr",
            "fibrinogen",
            "albumin",
            "globulin",
            "bilirubin",
            "bnp",
            "nt_probnp",
            "troponin",
            "creatine_kinase",
            "glucose",
            "cholesterol",
            "triglyceride",
            "ldl",
            "hdl",
            "egfr",
            "alt",
            "ast",
            "alp",
            "ggt",
            "ldh",
            "d_dimer",
            "crp",
            "lactate",
            "uric_acid",
            "cystatin",
            "lab_",
        )
    ):
        return "Laboratory tests"

    if any(
        kw in norm_name
        for kw in ("consciousness", "glasgow", "gcs", "edema", "rales", "orthopnea", "dyspnea", "symptom", "assessment", "score")
    ):
        return "Clinical assessments"

    if any(kw in norm_name for kw in ("age", "gender", "sex", "bmi", "height", "weight", "occupation", "marital", "ethnicity")):
        return "Demographics"

    return "Unknown or unresolved"


def _classify_variable_category(
    norm_name: str,
    table_role: str,
    dict_entry: DictionaryEntry | None,
    id_status: str,
) -> tuple[str, str, str, str]:
    """Classify variable into 14 categories and return (category, provenance, evidence_source, confidence)."""
    name_cat = _classify_by_column_name(norm_name, table_role)

    if id_status == "dictionary_verified_patient_identifier":
        return "Identifiers", "dictionary_confirmed", "dictionary_confirmed", "HIGH"

    if dict_entry is not None:
        dict_cat = _match_text_category(dict_entry.documented_category, is_definition=False)
        def_cat = _match_text_category(dict_entry.definition, is_definition=True)
        chosen = def_cat or dict_cat
        if chosen is not None:
            if name_cat == chosen:
                return chosen, "dictionary_confirmed", "dictionary_and_name_confirmed", "HIGH"
            return chosen, "dictionary_confirmed", "dictionary_confirmed", "HIGH"

    if name_cat != "Unknown or unresolved":
        return name_cat, "heuristic_pattern", "column_name_heuristic", "MEDIUM"

    return "Unknown or unresolved", "unresolved", "unresolved", "LOW"


def _derive_outcome_status(norm_name: str, category: str) -> str:
    """Derive separated outcome role status for each variable."""
    if category == "Follow-up variables" or any(
        k in norm_name for k in ("readmission_time", "re_admission_time", "death_time", "time_to_")
    ):
        if any(k in norm_name for k in ("time", "days_from", "days_to")):
            return "event_timing_variable"
        return "follow_up_tracking_variable"

    if any(k in norm_name for k in ("readmission", "re_admission")):
        if "28" in norm_name:
            return "primary_readmission_outcome"
        return "secondary_readmission_outcome"

    if any(k in norm_name for k in ("death", "mortality", "expired", "survival")):
        if "in_hospital" in norm_name or "hospitalization" in norm_name:
            return "in_hospital_outcome"
        return "mortality_outcome"

    if "outcome_during_hospitalization" in norm_name or norm_name == "hospital_outcome":
        return "in_hospital_outcome"

    if "return_to_emergency" in norm_name or "ed_visit" in norm_name:
        return "emergency_return_outcome"

    return "non_outcome"


def _infer_column_types(
    non_missing_vals: list[str],
    n_distinct: int,
    norm_name: str,
) -> tuple[str, str, float, str]:
    """Infer raw dtype profile, semantic data type, numeric parse rate, and categorical status."""
    if not non_missing_vals:
        return "empty", "empty", 0.0, "empty"

    n = len(non_missing_vals)
    int_hits = sum(1 for v in non_missing_vals if _INTEGER_RE.match(v))
    float_hits = sum(1 for v in non_missing_vals if _FLOAT_RE.match(v))
    date_hits = sum(1 for v in non_missing_vals if _DATE_RE.match(v))
    bool_tokens = {"0", "1", "0.0", "1.0", "yes", "no", "true", "false", "y", "n"}
    bool_hits = sum(1 for v in non_missing_vals if v.lower() in bool_tokens)

    numeric_rate = float_hits / n

    if numeric_rate == 1.0:
        raw_profile = "integer_string" if int_hits == n else "float_string"
    elif numeric_rate > 0.0:
        raw_profile = "mixed_numeric_text"
    elif date_hits / n >= 0.8:
        raw_profile = "date_string"
    else:
        raw_profile = "text_string"

    if date_hits / n >= 0.9:
        inferred = "datetime"
        cat_status = "non_categorical_datetime"
    elif bool_hits / n == 1.0 and n_distinct <= 2:
        inferred = "binary"
        cat_status = "binary"
    elif numeric_rate == 1.0:
        if int_hits == n and n_distinct <= 10 and (
            any(k in norm_name for k in ("class", "grade", "stage", "nyha", "killip", "level", "score", "type"))
            or n_distinct <= 6
        ):
            inferred = "integer_categorical_or_ordinal"
            cat_status = "potential_ordinal_or_categorical"
        else:
            inferred = "integer" if int_hits == n else "continuous_numeric"
            cat_status = "numeric"
    elif numeric_rate >= 0.8:
        inferred = "numeric_with_parse_failures"
        cat_status = "mixed_numeric"
    else:
        inferred = "categorical_or_text"
        cat_status = (
            "potential_categorical" if n_distinct <= 20 else "high_cardinality_text"
        )

    return raw_profile, inferred, numeric_rate, cat_status


def _potential_identifier_status(
    norm_name: str,
    orig_name: str,
    n_non_missing: int,
    n_distinct: int,
    dict_entry: DictionaryEntry | None,
    config: InspectionConfig,
) -> str:
    """Classify identifier role by prioritizing dictionary definitions over column names."""
    if norm_name.startswith("unnamed_") or norm_name.startswith("__blank_col"):
        return "row_index_candidate"

    if config.identity.prioritize_dictionary_semantics and dict_entry is not None:
        def_low = dict_entry.definition.lower()
        overrides = {o.lower() for o in config.identity.dictionary_patient_id_overrides}
        if any(pat in def_low for pat in config.identity.patient_id_definition_patterns):
            return "dictionary_verified_patient_identifier"
        if (norm_name in overrides or orig_name.lower() in overrides) and (
            "patient" in def_low and ("id" in def_low or "unique" in def_low or "identifier" in def_low)
        ):
            return "dictionary_verified_patient_identifier"
        if any(
            p in def_low
            for p in ("hospitalization id", "admission id", "episode id", "encounter id", "visit id")
        ):
            return "dictionary_verified_episode_identifier"

    if any(k in norm_name for k in ("patient_id", "subject_id", "mrn", "patient_no")):
        return "patient_identifier_candidate"

    if (
        any(k in norm_name for k in ("inpatient_number", "hadm_id", "admission_id", "visit_id", "encounter_id"))
        or norm_name == "id"
    ):
        return "heuristic_episode_or_patient_identifier_unverified"

    if n_non_missing >= 10 and n_distinct == n_non_missing and any(
        k in norm_name for k in ("id", "number", "no", "code", "key")
    ):
        return "unique_identifier_like"

    return "non_identifier"


def audit_schema_and_dictionary(
    loaded_tables: list[LoadedTable],
    config: InspectionConfig,
    logger: RestrictedSafeLogger,
) -> dict[str, Any]:
    """Audit every column across non-dictionary tables against data dictionaries."""
    dictionary_index = parse_data_dictionaries(loaded_tables)
    provisional_tokens = set(config.missingness.provisional_tokens)

    schema_records: list[VariableSchemaRecord] = []
    data_tables = [t for t in loaded_tables if t.role != "data_dictionary"]

    for table in data_tables:
        norm_names = [normalize_identifier_name(m.original_name) for m in table.column_mappings]
        norm_counts = Counter(norm_names)

        for mapping in table.column_mappings:
            orig = mapping.original_name
            norm = normalize_identifier_name(orig)
            series = table.df[mapping.internal_name]

            raw_strings = [("" if v is None else str(v)).strip() for v in series.tolist()]
            n_total = len(raw_strings)
            non_missing = [
                v for v in raw_strings if v != "" and v.lower() not in provisional_tokens
            ]
            strict_empty = sum(1 for v in raw_strings if v == "")
            token_missing = sum(
                1 for v in raw_strings if v != "" and v.lower() in provisional_tokens
            )
            n_non_missing = len(non_missing)
            n_missing = n_total - n_non_missing
            pct_missing = (n_missing / n_total * 100.0) if n_total > 0 else 0.0
            n_distinct = len(set(non_missing))

            raw_profile, inferred, num_rate, cat_status = _infer_column_types(
                non_missing, n_distinct, norm
            )

            dict_entry: DictionaryEntry | None = dictionary_index["by_exact"].get(orig)
            match_type = "exact" if dict_entry is not None else "unmatched"
            if dict_entry is None:
                dict_entry = dictionary_index["by_exact"].get(orig.lower())
                if dict_entry is not None:
                    match_type = "case_insensitive_exact"
            if dict_entry is None:
                dict_entry = dictionary_index["by_normalized"].get(norm)
                if dict_entry is not None:
                    match_type = "normalized"

            id_status = _potential_identifier_status(
                norm, orig, n_non_missing, n_distinct, dict_entry, config
            )
            category, cls_source, ev_source, confidence = _classify_variable_category(
                norm, table.role, dict_entry, id_status
            )
            outcome_status = _derive_outcome_status(norm, category)

            warnings: list[str] = []
            if mapping.is_duplicate_header:
                warnings.append("Duplicate column header in source table")
            if mapping.is_blank_header:
                warnings.append("Blank or unnamed column header")
            if norm_counts[norm] > 1:
                warnings.append("Normalized column name collision within table")
            if dict_entry is None:
                warnings.append("Undocumented variable (no dictionary match)")
            if token_missing > 0:
                warnings.append(
                    f"Contains {token_missing} provisional missing-value tokens (in addition to {strict_empty} empty cells)"
                )
            if 0.0 < num_rate < 1.0:
                warnings.append("Mixed numeric and non-numeric values")

            if dict_entry is None:
                eligibility = "UNDOCUMENTED_REQUIRES_DICTIONARY_VERIFICATION"
            else:
                eligibility = "PENDING_STEP_03_CLINICAL_AND_LEAKAGE_SCREENING"

            schema_records.append(
                VariableSchemaRecord(
                    table_name=table.table_name,
                    original_column_name=orig,
                    internal_column_name=mapping.internal_name,
                    normalized_name=norm,
                    column_index=mapping.column_index,
                    dictionary_matched=dict_entry is not None,
                    dictionary_match_type=match_type,
                    dictionary_definition=dict_entry.definition if dict_entry else "",
                    raw_dtype_profile=raw_profile,
                    inferred_data_type=inferred,
                    n_total=n_total,
                    n_non_missing=n_non_missing,
                    n_missing=n_missing,
                    pct_missing=pct_missing,
                    n_distinct_values=n_distinct,
                    numeric_parse_success_rate=num_rate,
                    potential_categorical_or_ordinal=cat_status,
                    potential_identifier_status=id_status,
                    documented_unit=dict_entry.unit if dict_entry else "",
                    documented_timing=dict_entry.timing if dict_entry else "",
                    documented_encoding=dict_entry.documented_encoding if dict_entry else "",
                    provisional_category=category,
                    classification_source=cls_source,
                    outcome_status=outcome_status,
                    potential_leakage_status="PENDING_STAGE_I",
                    evidence_source=ev_source,
                    confidence_level=confidence,
                    step_03_eligibility_status=eligibility,
                    validation_warnings=warnings,
                )
            )

    observed_norms = {r.normalized_name for r in schema_records}
    missing_from_data = [
        {
            "variable_name": entry.variable_name,
            "normalized_name": entry.normalized_name,
            "source_table": entry.source_table,
            "status": "DOCUMENTED_IN_DICTIONARY_NOT_FOUND_IN_DATA_TABLES",
        }
        for entry in dictionary_index["entries"]
        if entry.normalized_name not in observed_norms
    ]

    category_summary = dict(Counter(r.provisional_category for r in schema_records))
    provenance_summary = dict(Counter(r.classification_source for r in schema_records))

    logger.info(
        "STAGE",
        f"Stage D completed: profiled {len(schema_records)} columns across {len(data_tables)} data tables "
        f"({dictionary_index['dictionary_entries_count']} dictionary entries).",
    )

    return {
        "dictionary_index": dictionary_index,
        "schema_records": schema_records,
        "dictionary_only_variables": missing_from_data,
        "category_summary": category_summary,
        "provenance_summary": provenance_summary,
    }
