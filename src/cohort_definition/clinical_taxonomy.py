"""Stage F: 23-category clinical taxonomy, evidence hierarchy, and redundancy group definitions."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from dataset_inspection.dictionary_schema import DictionaryEntry

CLINICAL_CATEGORIES_23 = (
    "Demographics",
    "Anthropometric measurements",
    "Vital signs",
    "Heart failure characteristics",
    "Cardiac function",
    "Cardiovascular history",
    "Comorbidities",
    "Renal function",
    "Hematology",
    "Electrolytes",
    "Liver function",
    "Cardiac biomarkers",
    "Inflammatory biomarkers",
    "Lipid profile",
    "Blood gas measurements",
    "Neurological and functional assessments",
    "Hospital admission information",
    "Treatment and medication information",
    "Discharge information",
    "Outcomes and follow-up",
    "Identifiers",
    "Administrative variables",
    "Unresolved clinical variables",
)

EVIDENCE_HIERARCHY = (
    "1_OFFICIAL_VARIABLE_DEFINITION",
    "2_ORIGINAL_DATASET_PUBLICATION",
    "3_EXPLICIT_MEASUREMENT_TIME_DOCUMENTATION",
    "4_VERIFIED_CLINICAL_WORKFLOW",
    "5_CLINICAL_INTERPRETATION",
    "6_HEURISTIC_INFERENCE",
)

# Deterministic clinical score / equivalent representation groups for Stage K redundancy flagging.
REDUNDANCY_GROUP_RULES: tuple[tuple[str, tuple[str, ...], str], ...] = (
    (
        "ANTHROPOMETRIC_BMI_GROUP",
        ("bmi", "body_mass_index", "height", "weight"),
        "BMI is deterministically derived from weight / height^2; evaluate both forms in Step 04 sensitivity.",
    ),
    (
        "HEMODYNAMIC_BP_MAP_GROUP",
        ("systolic_blood_pressure", "diastolic_blood_pressure", "mean_arterial_pressure", "map", "pulse_pressure"),
        "MAP is derived from SBP and DBP; monitor collinearity in linear/parametric models in Step 04.",
    ),
    (
        "NEURO_GCS_COMPONENT_GROUP",
        ("glasgow_coma_scale", "gcs", "gcs_score", "eye_opening", "verbal_response", "movement", "consciousness"),
        "Total GCS score sums Eye, Verbal, and Motor subscores; flag component vs composite score in Step 04.",
    ),
    (
        "COMORBIDITY_CHARLSON_GROUP",
        (
            "cci_score",
            "charlson_index",
            "myocardial_infarction",
            "congestive_heart_failure",
            "peripheral_vascular_disease",
            "cerebrovascular_disease",
            "dementia",
            "copd",
            "connective_tissue_disease",
            "peptic_ulcer_disease",
            "diabetes",
            "liver_disease",
            "chronic_kidney_disease",
            "moderate_to_severe_chronic_kidney_disease",
            "hemiplegia",
            "leukemia",
            "malignant_lymphoma",
            "solid_tumor",
            "aids",
        ),
        "Charlson Comorbidity Index (CCI) aggregates individual binary comorbidities; compare composite vs components in Step 04.",
    ),
    (
        "RENAL_FILTRATION_GROUP",
        ("creatinine_enzymatic_method", "creatinine", "urea", "glomerular_filtration_rate", "egfr", "cystatin"),
        "eGFR is derived from serum creatinine, age, and sex; retain both for non-linear vs linear comparison in Step 04.",
    ),
    (
        "COAGULATION_PT_INR_GROUP",
        ("prothrombin_time", "prothrombin_time_ratio", "international_normalized_ratio", "inr"),
        "INR and PT ratio are deterministic transforms of prothrombin time; evaluate collinearity in Step 04.",
    ),
    (
        "ECHOCARDIOGRAPHY_GROUP",
        ("lvef", "left_ventricular_end_diastolic_diameter_lv", "lvedd", "mitral_valve_e", "mitral_valve_a", "ea"),
        "Derived echocardiographic ratios (E/A) and structural measures (all held pending timing verification).",
    ),
)


@dataclass(frozen=True)
class TaxonomyRule:
    """Clinical taxonomy rule specifying category, timing plausibility, and preprocessing hints."""

    category: str
    meaning_template: str
    default_preprocessing: str
    admission_workflow_plausible: bool
    requires_landmark_or_hold: str = "NONE"  # NONE, CONDITIONAL_24H, HOLD_TIMING, EXCLUDE_OUTCOME, EXCLUDE_LEAKAGE, EXCLUDE_PROXY, EXCLUDE_ID, EXCLUDE_INDEX


# Exact / normalized column mappings grounded in Zhang et al. (2021) Zigong v1.3 schema.
EXACT_ZIGONG_TAXONOMY: dict[str, TaxonomyRule] = {
    # Identifiers & structural index
    "inpatient_number": TaxonomyRule(
        "Identifiers",
        "Unique patient/inpatient index identifier defined by dictionary; retained strictly for grouping and traceability.",
        "Exclude from predictor matrix; retain for patient-grouped splitting and traceability.",
        False,
        "EXCLUDE_ID",
    ),
    "source_population_flag": TaxonomyRule(
        "Administrative variables",
        "Cohort eligibility screening flag indicating source population compatibility.",
        "Exclude from predictors; used solely for EX-05 population screening.",
        False,
        "EXCLUDE_INDEX",
    ),
    # Mandatory prohibited outcomes & follow-up timing
    "re_admission_within_28_days": TaxonomyRule(
        "Outcomes and follow-up",
        "Primary binary target outcome: dataset-defined 28-day hospital readmission.",
        "Primary target y; never permit inside predictor matrix.",
        False,
        "EXCLUDE_OUTCOME",
    ),
    "re_admission_within_3_months": TaxonomyRule(
        "Outcomes and follow-up",
        "Secondary 3-month readmission outcome.",
        "Exclude from predictors and primary 28-day modeling.",
        False,
        "EXCLUDE_OUTCOME",
    ),
    "re_admission_within_6_months": TaxonomyRule(
        "Outcomes and follow-up",
        "Secondary 6-month readmission outcome.",
        "Exclude from predictors and primary 28-day modeling.",
        False,
        "EXCLUDE_OUTCOME",
    ),
    "death_within_28_days": TaxonomyRule(
        "Outcomes and follow-up",
        "28-day mortality outcome (competing mortality endpoint).",
        "Exclude from predictors; use only in competing-outcome diagnostics.",
        False,
        "EXCLUDE_OUTCOME",
    ),
    "death_within_3_months": TaxonomyRule(
        "Outcomes and follow-up",
        "3-month mortality outcome.",
        "Exclude from predictors.",
        False,
        "EXCLUDE_OUTCOME",
    ),
    "death_within_6_months": TaxonomyRule(
        "Outcomes and follow-up",
        "6-month mortality outcome.",
        "Exclude from predictors.",
        False,
        "EXCLUDE_OUTCOME",
    ),
    "outcome_during_hospitalization": TaxonomyRule(
        "Outcomes and follow-up",
        "Multicategorical in-hospital clinical disposition/outcome (Alive, Dead, DischargeAgainstOrder, etc.).",
        "Exclude from predictors; used only for Cohort B/C sensitivity filtering.",
        False,
        "EXCLUDE_OUTCOME",
    ),
    "return_to_emergency_department_within_6_months": TaxonomyRule(
        "Outcomes and follow-up",
        "Post-discharge 6-month emergency department return outcome.",
        "Exclude from predictors.",
        False,
        "EXCLUDE_OUTCOME",
    ),
    "time_of_death_days_from_admission": TaxonomyRule(
        "Outcomes and follow-up",
        "Days from admission to death (post-prediction event timing).",
        "Exclude from predictors (temporal leakage); use only for competing-event ordering checks.",
        False,
        "EXCLUDE_LEAKAGE",
    ),
    "re_admission_time_days_from_admission": TaxonomyRule(
        "Outcomes and follow-up",
        "Days from admission to readmission (post-prediction event timing).",
        "Exclude from predictors (temporal leakage); use only for temporal-origin diagnostics.",
        False,
        "EXCLUDE_LEAKAGE",
    ),
    "time_to_emergency_department_within_6_months": TaxonomyRule(
        "Outcomes and follow-up",
        "Days to emergency department return (post-prediction event timing).",
        "Exclude from predictors (temporal leakage).",
        False,
        "EXCLUDE_LEAKAGE",
    ),
    "follow_up_status": TaxonomyRule(
        "Outcomes and follow-up",
        "Post-discharge telephone follow-up completion status.",
        "Exclude from predictors (post-prediction follow-up leakage).",
        False,
        "EXCLUDE_LEAKAGE",
    ),
    # Discharge & explicitly investigated non-admission variables
    "destinationdischarge": TaxonomyRule(
        "Discharge information",
        "Post-hospitalization discharge destination (e.g., Home, HealthcareFacility, Died); direct mortality/outcome proxy unavailable at admission.",
        "Exclude from predictors (outcome proxy and temporal leakage).",
        False,
        "EXCLUDE_PROXY",
    ),
    "destination_discharge": TaxonomyRule(
        "Discharge information",
        "Post-hospitalization discharge destination; direct mortality/outcome proxy unavailable at admission.",
        "Exclude from predictors (outcome proxy and temporal leakage).",
        False,
        "EXCLUDE_PROXY",
    ),
    "discharge_department": TaxonomyRule(
        "Discharge information",
        "Hospital department at discharge; determined at the end of hospitalization and unavailable at admission.",
        "Exclude from predictors (temporal leakage).",
        False,
        "EXCLUDE_LEAKAGE",
    ),
    "dischargeday": TaxonomyRule(
        "Discharge information",
        "Hospital length of stay (days from admission to discharge); strictly post-admission information unavailable at T_0.",
        "Exclude from predictors (temporal leakage).",
        False,
        "EXCLUDE_LEAKAGE",
    ),
    "discharge_day": TaxonomyRule(
        "Discharge information",
        "Hospital length of stay (days from admission to discharge); strictly post-admission information.",
        "Exclude from predictors (temporal leakage).",
        False,
        "EXCLUDE_LEAKAGE",
    ),
    "visit_times": TaxonomyRule(
        "Hospital admission information",
        "Number of hospital visits recorded in EHR; unclear whether strictly historical pre-index or cumulative across study window.",
        "Hold pending verification of strictly pre-index temporal truncation; barred from FS-A and FS-B.",
        False,
        "HOLD_TIMING",
    ),
    # Demographics & Anthropometrics
    "age": TaxonomyRule(
        "Demographics",
        "Patient age at index hospital admission.",
        "Numeric continuous/ordinal encoding; range validation [0, 120] years; fold-safe scaling.",
        True,
    ),
    "agecat": TaxonomyRule(
        "Demographics",
        "Categorized patient age stratum at admission.",
        "Ordinal/categorical encoding inside CV folds.",
        True,
    ),
    "gender": TaxonomyRule(
        "Demographics",
        "Patient biological sex recorded at admission.",
        "Whitespace/case normalization and binary encoding inside CV folds.",
        True,
    ),
    "occupation": TaxonomyRule(
        "Demographics",
        "Patient occupation recorded on admission face sheet.",
        "Rare-category grouping and categorical encoding inside CV folds.",
        True,
    ),
    "bmi": TaxonomyRule(
        "Anthropometric measurements",
        "Body mass index at admission.",
        "Numeric continuous; inspect extreme values and collinearity with height/weight in Step 04.",
        True,
    ),
    "height": TaxonomyRule(
        "Anthropometric measurements",
        "Standing/measured patient height at admission.",
        "Numeric continuous; fold-safe median imputation and scaling.",
        True,
    ),
    "weight": TaxonomyRule(
        "Anthropometric measurements",
        "Body weight at admission.",
        "Numeric continuous; fold-safe median imputation and scaling.",
        True,
    ),
    # Hospital admission & administrative dates
    "admission_date": TaxonomyRule(
        "Administrative variables",
        "Calendar date of index hospital admission (quasi-identifier / temporal drift field).",
        "Exclude raw date from predictor matrix (quasi-identifier); optionally inspect temporal drift separately.",
        False,
        "EXCLUDE_ID",
    ),
    "admission_way": TaxonomyRule(
        "Hospital admission information",
        "Route of hospital admission (e.g., Emergency vs Non-emergency).",
        "Categorical encoding inside CV folds.",
        True,
    ),
    "admission_ward": TaxonomyRule(
        "Hospital admission information",
        "Hospital ward to which patient was initially admitted.",
        "Categorical encoding inside CV folds.",
        True,
    ),
    # Vital signs
    "systolic_blood_pressure": TaxonomyRule("Vital signs", "Admission systolic blood pressure.", "Numeric continuous; fold-safe imputation/scaling.", True),
    "diastolic_blood_pressure": TaxonomyRule("Vital signs", "Admission diastolic blood pressure.", "Numeric continuous; fold-safe imputation/scaling.", True),
    "mean_arterial_pressure": TaxonomyRule("Vital signs", "Calculated or measured mean arterial pressure at admission.", "Numeric continuous; monitor collinearity with SBP/DBP.", True),
    "heart_rate": TaxonomyRule("Vital signs", "Admission heart rate.", "Numeric continuous; fold-safe imputation/scaling.", True),
    "pulse": TaxonomyRule("Vital signs", "Admission pulse rate.", "Numeric continuous; fold-safe imputation/scaling.", True),
    "respiration": TaxonomyRule("Vital signs", "Admission respiratory rate.", "Numeric continuous; fold-safe imputation/scaling.", True),
    "body_temperature": TaxonomyRule("Vital signs", "Admission body temperature.", "Numeric continuous; confirm Celsius unit consistency.", True),
    "temperature": TaxonomyRule("Vital signs", "Admission body temperature.", "Numeric continuous; confirm unit documentation before range clipping.", True),
    "spo2": TaxonomyRule("Vital signs", "Peripheral oxygen saturation.", "Numeric continuous; bounded [0, 100]%.", True),
    # Heart failure characteristics & Cardiac function
    "nyha_cardiac_function_classification": TaxonomyRule(
        "Heart failure characteristics",
        "New York Heart Association (NYHA) functional classification of heart failure severity.",
        "Ordinal encoding (I < II < III < IV) inside CV folds.",
        True,
    ),
    "killip_grade": TaxonomyRule(
        "Heart failure characteristics",
        "Killip clinical classification of heart failure severity post-MI/acute HF.",
        "Ordinal encoding (I < II < III < IV) inside CV folds.",
        True,
    ),
    "type_of_heart_failure": TaxonomyRule(
        "Heart failure characteristics",
        "Clinical classification of heart failure (left, right, or both).",
        "Categorical encoding inside CV folds.",
        True,
    ),
    "lvef": TaxonomyRule(
        "Cardiac function",
        "Left ventricular ejection fraction from inpatient echocardiography; exact acquisition time relative to T_0 admission unconfirmed.",
        "Hold pending clinical timing verification (inpatient echo may occur after T_0).",
        False,
        "HOLD_TIMING",
    ),
    "left_ventricular_end_diastolic_diameter_lv": TaxonomyRule(
        "Cardiac function",
        "Left ventricular end-diastolic diameter from inpatient echocardiography.",
        "Hold pending clinical timing verification (inpatient echo).",
        False,
        "HOLD_TIMING",
    ),
    # Neurological and functional assessments
    "glasgow_coma_scale": TaxonomyRule("Neurological and functional assessments", "Admission Glasgow Coma Scale total score.", "Numeric/ordinal; collinear with eye/verbal/motor subscores.", True),
    "gcs_score": TaxonomyRule("Neurological and functional assessments", "Glasgow Coma Scale score.", "Numeric/ordinal.", True),
    "consciousness": TaxonomyRule("Neurological and functional assessments", "Level of consciousness assessed at admission.", "Categorical/ordinal encoding inside CV folds.", True),
    "eye_opening": TaxonomyRule("Neurological and functional assessments", "GCS eye-opening subscore at admission.", "Ordinal encoding inside CV folds.", True),
    "verbal_response": TaxonomyRule("Neurological and functional assessments", "GCS verbal-response subscore at admission.", "Ordinal encoding inside CV folds.", True),
    "movement": TaxonomyRule("Neurological and functional assessments", "GCS motor-response subscore at admission.", "Ordinal encoding inside CV folds.", True),
    "respiratory_support": TaxonomyRule("Treatment and medication information", "In-hospital respiratory support / mechanical ventilation indicator; timing relative to T_0 unconfirmed.", "Hold pending admission vs inpatient treatment timing confirmation.", False, "HOLD_TIMING"),
    "oxygen_inhalation": TaxonomyRule("Treatment and medication information", "Supplemental oxygen therapy indicator; inpatient vs admission timing unconfirmed.", "Hold pending admission vs inpatient treatment timing confirmation.", False, "HOLD_TIMING"),
    "acute_renal_failure": TaxonomyRule(
        "Comorbidities",
        "Acute renal failure / AKI diagnosis; may reflect an acute in-hospital event developing after baseline assessment.",
        "Hold pending verification that onset preceded admission assessment window; barred from FS-A and FS-B.",
        False,
        "HOLD_TIMING",
    ),
    "type_ii_respiratory_failure": TaxonomyRule(
        "Heart failure characteristics",
        "Type II respiratory failure; may reflect acute inpatient respiratory deterioration post-admission.",
        "Hold pending admission-onset timing verification; barred from FS-A and FS-B.",
        False,
        "HOLD_TIMING",
    ),
}


def get_redundancy_group(norm_name: str) -> tuple[str, str]:
    """Return redundancy/derived-score group identifier and policy note if applicable."""
    for group_name, tokens, note in REDUNDANCY_GROUP_RULES:
        if any(
            norm_name == tok
            or norm_name.startswith(tok + "_")
            or norm_name.endswith("_" + tok)
            for tok in tokens
        ):
            return group_name, note
    return "NONE", ""


def _keyword_match_any(text: str, keywords: tuple[str, ...]) -> bool:
    """Return True if any keyword appears as a whole word/phrase in lowercased text."""
    return any(re.search(rf"\b{re.escape(kw)}\b", text) is not None for kw in keywords)


def classify_clinical_taxonomy(
    norm_name: str,
    orig_name: str,
    dict_entry: DictionaryEntry | None,
    id_status: str,
    outcome_status: str,
    table_role: str,
) -> TaxonomyRule:
    """Map a variable deterministically to one of the 23 clinical categories and timing rules."""
    if norm_name.startswith("unnamed_") or norm_name.startswith("__blank_col"):
        return TaxonomyRule(
            "Administrative variables",
            "Blank or automatically generated spreadsheet index column.",
            "Exclude structurally before modeling.",
            False,
            "EXCLUDE_INDEX",
        )

    if norm_name in EXACT_ZIGONG_TAXONOMY:
        return EXACT_ZIGONG_TAXONOMY[norm_name]

    if id_status in {
        "dictionary_verified_patient_identifier",
        "dictionary_verified_episode_identifier",
        "patient_identifier_candidate",
        "heuristic_episode_or_patient_identifier_unverified",
        "unique_identifier_like",
    }:
        return TaxonomyRule(
            "Identifiers",
            "Patient or hospitalization identifier column; never admissible as predictor.",
            "Exclude from predictors; retain only patient ID for grouping.",
            False,
            "EXCLUDE_ID",
        )

    if outcome_status in {
        "primary_readmission_outcome",
        "secondary_readmission_outcome",
        "mortality_outcome",
        "in_hospital_outcome",
        "emergency_return_outcome",
    }:
        return TaxonomyRule(
            "Outcomes and follow-up",
            "Primary, secondary, or competing clinical outcome variable.",
            "Exclude from predictors.",
            False,
            "EXCLUDE_OUTCOME",
        )

    if outcome_status in {"event_timing_variable", "follow_up_tracking_variable"}:
        return TaxonomyRule(
            "Outcomes and follow-up",
            "Post-index event timing or follow-up tracking variable.",
            "Exclude from predictors (temporal leakage).",
            False,
            "EXCLUDE_LEAKAGE",
        )

    if table_role == "medication_table":
        return TaxonomyRule(
            "Treatment and medication information",
            "Secondary medication administration/prescription record from dat_md.csv.",
            "Deferred outside primary admission matrix unless pre-prediction timing is established.",
            False,
            "HOLD_TIMING",
        )

    # Combine dictionary text (higher priority) and normalized name for remaining clinical domains.
    doc_text = (
        f"{dict_entry.definition} {dict_entry.documented_category}".lower()
        if dict_entry is not None
        else ""
    )
    combined = f"{doc_text} {norm_name.replace('_', ' ')}".strip()

    # Discharge leakage checks
    if _keyword_match_any(combined, ("discharge destination", "destination discharge", "discharge disposition")):
        return TaxonomyRule("Discharge information", "Discharge disposition proxy variable.", "Exclude as outcome proxy.", False, "EXCLUDE_PROXY")
    if _keyword_match_any(combined, ("discharge", "length of stay", "length of hospital stay")):
        return TaxonomyRule("Discharge information", "Discharge-time administrative or stay-duration variable.", "Exclude as temporal leakage.", False, "EXCLUDE_LEAKAGE")

    # Comorbidities & Cardiovascular history (checked BEFORE lab keywords so liver.disease / CHF / CKD stay comorbidities)
    if _keyword_match_any(
        combined,
        (
            "myocardial infarction",
            "coronary",
            "angina",
            "ischemic heart",
            "atrial fibrillation",
            "arrhythmia",
            "pacemaker",
            "valvular",
            "cardiovascular history",
            "pci",
            "cabg",
        ),
    ):
        return TaxonomyRule("Cardiovascular history", "Prior cardiovascular diagnosis or cardiac comorbidity documented at admission.", "Binary/categorical encoding in CV folds.", True, "CONDITIONAL_24H")

    if _keyword_match_any(
        combined,
        (
            "comorbid",
            "comorbidity",
            "comorbidities",
            "charlson",
            "cci",
            "diabetes",
            "hypertension",
            "liver disease",
            "renal disease",
            "kidney disease",
            "chronic kidney",
            "congestive heart failure",
            "peripheral vascular",
            "cerebrovascular",
            "stroke",
            "dementia",
            "copd",
            "chronic obstructive",
            "connective tissue",
            "peptic ulcer",
            "hemiplegia",
            "leukemia",
            "lymphoma",
            "solid tumor",
            "malignancy",
            "aids",
            "hiv",
            "history of",
            "smoking",
            "alcohol",
        ),
    ):
        return TaxonomyRule("Comorbidities", "Chronic comorbid condition or baseline medical history indicator.", "Binary/categorical encoding in CV folds.", True, "CONDITIONAL_24H")

    # Echocardiography / Cardiac function
    if _keyword_match_any(combined, ("echocardiography", "echocardiographic", "echocardiogram", "ejection fraction", "lvef", "mitral", "tricuspid", "aortic", "ventricular", "septal", "e/a ratio", "ea ratio")):
        return TaxonomyRule("Cardiac function", "Inpatient cardiac imaging or echocardiographic parameter.", "Hold pending admission-time acquisition verification.", False, "HOLD_TIMING")

    if _keyword_match_any(combined, ("nyha", "killip", "heart failure")):
        return TaxonomyRule("Heart failure characteristics", "Heart failure clinical classification or presentation feature.", "Ordinal/categorical encoding in CV folds.", True, "CONDITIONAL_24H")

    # Cardiac biomarkers
    if _keyword_match_any(combined, ("bnp", "natriuretic peptide", "troponin", "creatine kinase", "ck mb", "ck_mb", "myoglobin")):
        return TaxonomyRule("Cardiac biomarkers", "Serum cardiac injury or myocardial wall-stress biomarker.", "Numeric continuous (expect heavy right skew; fold-safe transform).", True, "CONDITIONAL_24H")

    # Inflammatory biomarkers
    if _keyword_match_any(combined, ("c reactive protein", "c-reactive protein", "crp", "hs crp", "procalcitonin", "pct", "interleukin", "erythrocyte sedimentation", "esr")):
        return TaxonomyRule("Inflammatory biomarkers", "Systemic inflammatory serum biomarker.", "Numeric continuous (heavy right skew; fold-safe transform).", True, "CONDITIONAL_24H")

    # Renal function
    if _keyword_match_any(combined, ("creatinine", "urea", "bun", "uric acid", "cystatin", "glomerular filtration", "egfr", "gfr")):
        return TaxonomyRule("Renal function", "Renal function laboratory measurement.", "Numeric continuous; fold-safe imputation/scaling.", True, "CONDITIONAL_24H")

    # Electrolytes
    if _keyword_match_any(combined, ("sodium", "potassium", "chloride", "calcium", "magnesium", "phosphorus", "bicarbonate", "electrolyte")):
        return TaxonomyRule("Electrolytes", "Serum electrolyte laboratory measurement.", "Numeric continuous; fold-safe imputation/scaling.", True, "CONDITIONAL_24H")

    # Liver function
    if _keyword_match_any(combined, ("bilirubin", "aminotransferase", "transaminase", "alt", "ast", "alkaline phosphatase", "alp", "glutamyl", "ggt", "albumin", "globulin", "total protein", "cholinesterase", "lactate dehydrogenase", "ldh")):
        return TaxonomyRule("Liver function", "Hepatic panel or serum protein laboratory measurement.", "Numeric continuous; fold-safe imputation/scaling.", True, "CONDITIONAL_24H")

    # Hematology & Coagulation
    if _keyword_match_any(combined, ("hemoglobin", "hematocrit", "platelet", "white blood", "wbc", "red blood", "rbc", "neutrophil", "lymphocyte", "monocyte", "eosinophil", "basophil", "mcv", "mch", "mchc", "rdw", "prothrombin", "thrombin", "aptt", "inr", "fibrinogen", "d dimer", "d-dimer", "coagulation", "mean corpuscular")):
        return TaxonomyRule("Hematology", "Complete blood count or coagulation laboratory measurement.", "Numeric continuous; fold-safe imputation/scaling.", True, "CONDITIONAL_24H")

    # Lipid profile
    if _keyword_match_any(combined, ("cholesterol", "triglyceride", "ldl", "hdl", "lipoprotein", "apolipoprotein")):
        return TaxonomyRule("Lipid profile", "Serum lipid profile measurement.", "Numeric continuous; fold-safe imputation/scaling.", True, "CONDITIONAL_24H")

    # Blood gas measurements
    if _keyword_match_any(combined, ("arterial blood", "blood gas", "pao2", "paco2", "lactate", "base excess", "ph", "oxygen partial", "carbon dioxide", "fio2", "oxyhemoglobin")):
        return TaxonomyRule("Blood gas measurements", "Blood gas or acid-base laboratory measurement.", "Numeric continuous; check substantial missingness in Step 04.", True, "CONDITIONAL_24H")

    # Vital signs & Anthropometrics
    if _keyword_match_any(combined, ("blood pressure", "heart rate", "pulse", "temperature", "respiration", "respiratory rate", "spo2", "oxygen saturation")):
        return TaxonomyRule("Vital signs", "Baseline physiological vital sign measurement.", "Numeric continuous; fold-safe imputation/scaling.", True)
    if _keyword_match_any(combined, ("bmi", "body mass", "height", "weight")):
        return TaxonomyRule("Anthropometric measurements", "Anthropometric body size measurement.", "Numeric continuous; check BMI redundancy group.", True)

    # Neurological & functional
    if _keyword_match_any(combined, ("glasgow", "gcs", "consciousness", "coma", "edema", "dyspnea", "orthopnea", "rales")):
        return TaxonomyRule("Neurological and functional assessments", "Neurological status or bedside clinical exam assessment.", "Ordinal/categorical encoding inside CV folds.", True, "CONDITIONAL_24H")

    # Demographics
    if _keyword_match_any(combined, ("age", "gender", "sex", "marital", "occupation", "ethnicity", "demographic", "demographics")):
        return TaxonomyRule("Demographics", "Baseline patient demographic characteristic.", "Categorical/numeric encoding inside CV folds.", True)

    # Hospital admission & treatment
    if _keyword_match_any(combined, ("admission", "ward admitted", "route of admission")):
        return TaxonomyRule("Hospital admission information", "Admission-time clinical logistics or triage attribute.", "Categorical encoding inside CV folds.", True)
    if _keyword_match_any(combined, ("medication", "drug", "prescription", "therapy", "treatment", "diuretic", "beta blocker", "inotrope", "vasodilator", "ventilation", "ventilator", "support")):
        return TaxonomyRule("Treatment and medication information", "Inpatient treatment or medication exposure; requires pre-prediction timing confirmation.", "Hold pending timing verification relative to T_0.", False, "HOLD_TIMING")

    # General serum / glucose / unknown lab
    if _keyword_match_any(combined, ("glucose", "serum", "plasma", "laboratory", "assay")):
        return TaxonomyRule("Unresolved clinical variables", "Laboratory variable requiring specific panel mapping and timing verification.", "Review clinical category and measurement timing.", True, "CONDITIONAL_24H")

    return TaxonomyRule(
        "Unresolved clinical variables",
        "Unresolved variable lacking verified dictionary definition or clinical category assignment.",
        "Hold pending manual clinical review; barred from primary feature matrices.",
        False,
        "HOLD_TIMING",
    )
