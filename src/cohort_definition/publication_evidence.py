"""Stage F/G: Variable-level publication timing evidence registry grounded in Zhang et al. (Scientific Data, 2021)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from dataset_inspection.dictionary_schema import normalize_identifier_name

DOI_URL = "https://doi.org/10.1038/s41597-021-00835-9"
NATURE_URL = "https://www.nature.com/articles/s41597-021-00835-9"
PHYSIONET_URL = "https://physionet.org/content/heart-failure-zigong/1.3/"
EVIDENCE_SOURCE_PUB = "Zhang et al., Scientific Data 8, 46 (2021); PhysioNet heart-failure-zigong v1.3"

TIMING_WINDOWS_8 = (
    "PRE_ADMISSION_HISTORY",
    "ADMISSION_BASELINE",
    "ADMISSION_DAY_MEASUREMENT",
    "DAY_ONE_LABORATORY",
    "IN_HOSPITAL_UNSPECIFIED",
    "AT_DISCHARGE",
    "POST_DISCHARGE",
    "UNRESOLVED_TIMING",
)


@dataclass(frozen=True)
class PublicationTimingEvidence:
    """Variable-level timing evidence record anchored to Zhang et al. (2021) and PhysioNet v1.3."""

    original_variable_name: str
    clinical_meaning: str
    evidence_source: str
    doi_or_url: str
    publication_section: str
    supporting_timing_statement: str
    documented_measurement_window: str
    earliest_justified_availability: str
    evidence_confidence: str
    eligibility_decision: str
    scientific_rationale: str
    clinical_category_override: str = ""
    feature_set_scope: str = "HELD"  # FS_A_AND_FS_B, FS_B_MAIN, FS_C_HELD, EXCLUDED, HELD

    def to_dict(self) -> dict[str, Any]:
        """Serialize all 11 required timing-evidence registry fields cleanly."""
        return {
            "original_variable_name": self.original_variable_name,
            "clinical_meaning": self.clinical_meaning,
            "evidence_source": self.evidence_source,
            "doi_or_url": self.doi_or_url,
            "publication_section": self.publication_section,
            "supporting_timing_statement": self.supporting_timing_statement,
            "documented_measurement_window": self.documented_measurement_window,
            "earliest_justified_availability": self.earliest_justified_availability,
            "evidence_confidence": self.evidence_confidence,
            "eligibility_decision": self.eligibility_decision,
            "scientific_rationale": self.scientific_rationale,
        }


def _pub(
    orig: str,
    meaning: str,
    section: str,
    statement: str,
    window: str,
    earliest: str,
    confidence: str,
    decision: str,
    rationale: str,
    scope: str,
    category: str = "",
) -> tuple[str, PublicationTimingEvidence]:
    """Construct normalized-keyed PublicationTimingEvidence entry."""
    norm = normalize_identifier_name(orig)
    return (
        norm,
        PublicationTimingEvidence(
            original_variable_name=orig,
            clinical_meaning=meaning,
            evidence_source=EVIDENCE_SOURCE_PUB,
            doi_or_url=f"{DOI_URL} | {PHYSIONET_URL}",
            publication_section=section,
            supporting_timing_statement=statement,
            documented_measurement_window=window,
            earliest_justified_availability=earliest,
            evidence_confidence=confidence,
            eligibility_decision=decision,
            scientific_rationale=rationale,
            clinical_category_override=category,
            feature_set_scope=scope,
        ),
    )


_STMT_FRONT_SHEET = (
    "Demographic data and admission triage fields were extracted from the first sheet (front sheet) "
    "of the medical records upon hospital admission."
)
_STMT_ADM_NOTES = (
    "Baseline chronic comorbidities and medical histories were extracted from physician admission notes."
)
_STMT_ADM_DAY_CLINICAL = (
    "Baseline clinical characteristics (vitals, anthropometrics, HF class, GCS) were measured on the day "
    "of hospital admission; calendar day does not prove instantaneous hour-zero availability."
)
_STMT_DAY_ONE_LAB = (
    "Laboratory findings were obtained on day one of hospital admission; calendar day one does not prove "
    "instantaneous hour-zero or rolling 24-hour specimen availability."
)
_STMT_IN_HOSP_ECHO = (
    "Echocardiographic examinations were performed during index hospitalization without an explicit hour-zero "
    "or guaranteed day-one acquisition timestamp."
)
_STMT_IN_HOSP_ACUTE_OR_TX = (
    "Recorded during index hospitalization without verified pre-assessment-window onset or pre-T_0 order timestamp."
)
_STMT_DISCHARGE = "Discharge-stage administrative or disposition variable recorded at hospital discharge."
_STMT_OUTCOME_FOLLOWUP = (
    "Post-index clinical outcome or follow-up event timing captured during stay or mandatory 28d/3m/6m follow-up."
)


def _build_registry() -> dict[str, PublicationTimingEvidence]:
    """Build exact variable-level Zigong v1.3 timing evidence registry."""
    entries: list[tuple[str, PublicationTimingEvidence]] = []

    # 1. Demographics & Front-Sheet Admission Baseline (FS-A & FS-B)
    for orig, meaning, cat in (
        ("age", "Patient age at index admission (years)", "Demographics"),
        ("ageCat", "Categorized patient age stratum at admission", "Demographics"),
        ("gender", "Biological sex recorded on medical record front sheet", "Demographics"),
        ("occupation", "Patient occupation category recorded on admission front sheet", "Demographics"),
        ("admission.way", "Route of hospital admission (Emergency vs Non-emergency)", "Hospital admission information"),
        ("admission.ward", "Hospital ward assigned upon initial admission", "Hospital admission information"),
    ):
        win = "PRE_ADMISSION_HISTORY" if orig in {"age", "ageCat", "gender", "occupation"} else "ADMISSION_BASELINE"
        entries.append(
            _pub(
                orig,
                meaning,
                "Methods — Data Extraction (Front Sheet)",
                _STMT_FRONT_SHEET,
                win,
                "At admission presentation (front sheet / pre-admission demographic attribute)",
                "HIGH",
                "ELIGIBLE_CONFIRMED",
                "Explicitly documented front-sheet admission attribute; eligible for both FS-A minimal baseline and FS-B main set.",
                "FS_A_AND_FS_B",
                cat,
            )
        )

    # 2. Admission-Note Chronic Comorbidities & Medical History (FS-A & FS-B)
    chronic_comorbs = (
        ("myocardial.infarction", "Prior myocardial infarction history", "Cardiovascular history"),
        ("congestive.heart.failure", "Pre-existing congestive heart failure comorbidity", "Comorbidities"),
        ("peripheral.vascular.disease", "Comorbid peripheral vascular disease", "Comorbidities"),
        ("cerebrovascular.disease", "Comorbid cerebrovascular disease / prior stroke", "Comorbidities"),
        ("dementia", "Comorbid dementia documented in admission history", "Comorbidities"),
        ("Chronic.obstructive.pulmonary.disease", "Comorbid chronic obstructive pulmonary disease (COPD)", "Comorbidities"),
        ("COPD", "Comorbid chronic obstructive pulmonary disease (COPD)", "Comorbidities"),
        ("connective.tissue.disease", "Comorbid connective tissue disease", "Comorbidities"),
        ("peptic.ulcer.disease", "Comorbid peptic ulcer disease", "Comorbidities"),
        ("diabetes", "Comorbid diabetes mellitus", "Comorbidities"),
        ("moderate.to.severe.chronic.kidney.disease", "Comorbid moderate-to-severe chronic kidney disease", "Comorbidities"),
        ("chronic.kidney.disease", "Comorbid chronic kidney disease", "Comorbidities"),
        ("hemiplegia", "Comorbid hemiplegia", "Comorbidities"),
        ("leukemia", "Comorbid leukemia malignancy", "Comorbidities"),
        ("malignant.lymphoma", "Comorbid malignant lymphoma", "Comorbidities"),
        ("solid.tumor", "Comorbid solid tumor malignancy", "Comorbidities"),
        ("liver.disease", "Comorbid moderate-to-severe liver disease", "Comorbidities"),
        ("AIDS", "Comorbid acquired immunodeficiency syndrome", "Comorbidities"),
        ("CCI.score", "Charlson Comorbidity Index computed from chronic admission-note history", "Comorbidities"),
        ("hypertension", "Comorbid hypertension", "Comorbidities"),
        ("atrial.fibrillation", "Comorbid atrial fibrillation", "Cardiovascular history"),
        ("diabetes.comorbidity", "Comorbid diabetes indicator", "Comorbidities"),
    )
    for orig, meaning, cat in chronic_comorbs:
        entries.append(
            _pub(
                orig,
                meaning,
                "Methods — Data Extraction (Admission Notes)",
                _STMT_ADM_NOTES,
                "PRE_ADMISSION_HISTORY",
                "At admission (pre-existing chronic comorbidity extracted from admission notes)",
                "HIGH",
                "ELIGIBLE_CONFIRMED",
                "Chronic comorbidity documented in admission notes; note in-hospital acute complications are excluded separately.",
                "FS_A_AND_FS_B",
                cat,
            )
        )

    # 3. Admission-Day Baseline Clinical Characteristics (FS-B main candidate; NOT FS-A hour-zero)
    adm_day_vars = (
        ("height", "Patient height measured on admission day", "Anthropometric measurements"),
        ("weight", "Patient body weight measured on admission day", "Anthropometric measurements"),
        ("BMI", "Body mass index derived from admission height and weight", "Anthropometric measurements"),
        ("body.temperature", "Body temperature recorded on day of admission", "Vital signs"),
        ("temperature", "Body temperature recorded on day of admission", "Vital signs"),
        ("pulse", "Admission-day pulse rate", "Vital signs"),
        ("heart.rate", "Admission-day heart rate", "Vital signs"),
        ("respiration", "Admission-day respiratory rate", "Vital signs"),
        ("systolic.blood.pressure", "Admission-day systolic blood pressure", "Vital signs"),
        ("diastolic.blood.pressure", "Admission-day diastolic blood pressure", "Vital signs"),
        ("map", "Admission-day mean arterial pressure", "Vital signs"),
        ("mean.arterial.pressure", "Admission-day mean arterial pressure", "Vital signs"),
        ("SPO2", "Admission-day peripheral oxygen saturation", "Vital signs"),
        ("type.of.heart.failure", "Clinical classification of heart failure (Left / Right / Both) on admission", "Heart failure characteristics"),
        ("NYHA.cardiac.function.classification", "NYHA heart failure functional class (I-IV) on admission day", "Heart failure characteristics"),
        ("Killip.grade", "Killip clinical severity grade (I-IV) on admission day", "Heart failure characteristics"),
        ("consciousness", "Baseline consciousness assessment on admission day", "Neurological and functional assessments"),
        ("eye.opening", "Glasgow Coma Scale eye-opening subscore on admission day", "Neurological and functional assessments"),
        ("verbal.response", "Glasgow Coma Scale verbal-response subscore on admission day", "Neurological and functional assessments"),
        ("movement", "Glasgow Coma Scale motor-response subscore on admission day", "Neurological and functional assessments"),
        ("GCS", "Glasgow Coma Scale total score on admission day", "Neurological and functional assessments"),
        ("Glasgow.coma.scale", "Glasgow Coma Scale total score on admission day", "Neurological and functional assessments"),
    )
    for orig, meaning, cat in adm_day_vars:
        entries.append(
            _pub(
                orig,
                meaning,
                "Methods & Data Records — Baseline Clinical Characteristics",
                _STMT_ADM_DAY_CLINICAL,
                "ADMISSION_DAY_MEASUREMENT",
                "Calendar day of hospital admission (NOT guaranteed instantaneous hour-zero)",
                "HIGH",
                "ELIGIBLE_CONFIRMED",
                "Explicitly documented as measured on the day of hospital admission; admitted to FS-B main admission-day assessment set.",
                "FS_B_MAIN",
                cat,
            )
        )

    # 4. Day-One Laboratory Findings (FS-B main candidate; NOT FS-A hour-zero)
    day_one_labs = (
        # Hematology & Coagulation
        ("white.blood.cell", "White blood cell count", "Hematology"),
        ("red.blood.cell", "Red blood cell count", "Hematology"),
        ("hemoglobin", "Hemoglobin concentration", "Hematology"),
        ("hematocrit", "Hematocrit percentage", "Hematology"),
        ("mean.corpuscular.volume", "Mean corpuscular volume (MCV)", "Hematology"),
        ("mean.hemoglobin.volume", "Mean corpuscular hemoglobin (MCH)", "Hematology"),
        ("mean.hemoglobin.concentration", "Mean corpuscular hemoglobin concentration (MCHC)", "Hematology"),
        ("platelet", "Platelet count", "Hematology"),
        ("mean.platelet.volume", "Mean platelet volume (MPV)", "Hematology"),
        ("platelet.distribution.width", "Platelet distribution width (PDW)", "Hematology"),
        ("platelet.hematocrit", "Plateletcrit (PCT)", "Hematology"),
        ("neutrophil.ratio", "Neutrophil percentage", "Hematology"),
        ("neutrophil.count", "Absolute neutrophil count", "Hematology"),
        ("lymphocyte.ratio", "Lymphocyte percentage", "Hematology"),
        ("lymphocyte.count", "Absolute lymphocyte count", "Hematology"),
        ("monocyte.ratio", "Monocyte percentage", "Hematology"),
        ("monocyte.count", "Absolute monocyte count", "Hematology"),
        ("eosinophil.ratio", "Eosinophil percentage", "Hematology"),
        ("eosinophil.count", "Absolute eosinophil count", "Hematology"),
        ("basophil.ratio", "Basophil percentage", "Hematology"),
        ("basophil.count", "Absolute basophil count", "Hematology"),
        ("red.blood.cell.distribution.width.SD", "RDW-SD", "Hematology"),
        ("red.blood.cell.distribution.width.CV", "RDW-CV", "Hematology"),
        ("nucleated.red.blood.cell.ratio", "Nucleated RBC ratio", "Hematology"),
        ("nucleated.red.blood.cell.count", "Nucleated RBC count", "Hematology"),
        ("prothrombin.time", "Prothrombin time (PT)", "Hematology"),
        ("prothrombin.time.ratio", "Prothrombin time ratio (INR)", "Hematology"),
        ("international.normalized.ratio", "International normalized ratio (INR)", "Hematology"),
        ("prothrombin.activity", "Prothrombin time activity", "Hematology"),
        ("activated.partial.thromboplastin.time", "Activated partial thromboplastin time (APTT)", "Hematology"),
        ("thrombin.time", "Thrombin time (TT)", "Hematology"),
        ("fibrinogen", "Serum fibrinogen concentration", "Hematology"),
        ("D.dimer", "Plasma D-dimer", "Hematology"),
        # Renal Function
        ("creatinine.enzymatic.method", "Serum creatinine (enzymatic assay)", "Renal function"),
        ("urea", "Blood urea nitrogen / serum urea", "Renal function"),
        ("uric.acid", "Serum uric acid", "Renal function"),
        ("cystatin", "Serum cystatin C", "Renal function"),
        ("glomerular.filtration.rate", "Estimated glomerular filtration rate (eGFR)", "Renal function"),
        # Electrolytes
        ("sodium", "Serum sodium", "Electrolytes"),
        ("potassium", "Serum potassium", "Electrolytes"),
        ("chloride", "Serum chloride", "Electrolytes"),
        ("calcium", "Serum total calcium", "Electrolytes"),
        ("free.calcium", "Serum ionized/free calcium", "Electrolytes"),
        ("magnesium", "Serum magnesium", "Electrolytes"),
        ("phosphorus", "Serum phosphorus", "Electrolytes"),
        ("carbon.dioxide.binding.capacity", "Serum CO2 binding capacity", "Electrolytes"),
        ("anion.gap", "Serum anion gap", "Electrolytes"),
        # Liver Function
        ("albumin", "Serum albumin", "Liver function"),
        ("globulin", "Serum globulin", "Liver function"),
        ("total.protein", "Serum total protein", "Liver function"),
        ("white.globulin.ratio", "Albumin-to-globulin ratio", "Liver function"),
        ("total.bilirubin", "Serum total bilirubin", "Liver function"),
        ("direct.bilirubin", "Serum direct bilirubin", "Liver function"),
        ("indirect.bilirubin", "Serum indirect bilirubin", "Liver function"),
        ("total.bile.acid", "Serum total bile acid", "Liver function"),
        ("alanine.aminotransferase", "Serum alanine aminotransferase (ALT)", "Liver function"),
        ("glutamic.pyruvic.transaminase", "Serum alanine aminotransferase (GPT/ALT)", "Liver function"),
        ("aspartate.aminotransferase", "Serum aspartate aminotransferase (AST)", "Liver function"),
        ("glutamic.oxalacetic.transaminase", "Serum aspartate aminotransferase (GOT/AST)", "Liver function"),
        ("alkaline.phosphatase", "Serum alkaline phosphatase (ALP)", "Liver function"),
        ("glutamyltranspeptidase", "Serum gamma-glutamyl transpeptidase (GGT)", "Liver function"),
        ("gamma.glutamyl.transpeptidase", "Serum gamma-glutamyl transpeptidase (GGT)", "Liver function"),
        ("cholinesterase", "Serum cholinesterase", "Liver function"),
        ("lactate.dehydrogenase", "Serum lactate dehydrogenase (LDH)", "Liver function"),
        ("hydroxybutyrate.dehydrogenase", "Serum alpha-hydroxybutyrate dehydrogenase", "Liver function"),
        ("adenosine.deaminase", "Serum adenosine deaminase", "Liver function"),
        ("nucleotidase", "Serum 5'-nucleotidase", "Liver function"),
        ("fucosidase", "Serum alpha-L-fucosidase", "Liver function"),
        ("glutamic.acid.aminotransferase.ratio", "AST/ALT ratio", "Liver function"),
        # Cardiac Biomarkers
        ("BNP", "Brain natriuretic peptide (BNP)", "Cardiac biomarkers"),
        ("brain.natriuretic.peptide", "Brain natriuretic peptide (BNP)", "Cardiac biomarkers"),
        ("NT.proBNP", "N-terminal pro-BNP", "Cardiac biomarkers"),
        ("high.sensitivity.troponin", "High-sensitivity cardiac troponin", "Cardiac biomarkers"),
        ("troponin", "Cardiac troponin", "Cardiac biomarkers"),
        ("creatine.kinase", "Serum creatine kinase (CK)", "Cardiac biomarkers"),
        ("creatine.kinase.isoenzyme", "Creatine kinase MB isoenzyme (CK-MB)", "Cardiac biomarkers"),
        ("creatine.kinase.isoenzyme.to.creatine.kinase", "CK-MB to total CK ratio", "Cardiac biomarkers"),
        ("myoglobin", "Serum myoglobin", "Cardiac biomarkers"),
        ("homocysteine", "Serum homocysteine", "Cardiac biomarkers"),
        # Inflammatory Biomarkers
        ("high.sensitivity.C.reactive.protein", "High-sensitivity C-reactive protein (hs-CRP)", "Inflammatory biomarkers"),
        ("C.reactive.protein", "C-reactive protein (CRP)", "Inflammatory biomarkers"),
        ("procalcitonin", "Serum procalcitonin (PCT)", "Inflammatory biomarkers"),
        # Lipid Profile & Metabolic/Endocrine
        ("total.cholesterol", "Serum total cholesterol", "Lipid profile"),
        ("cholesterol", "Serum total cholesterol", "Lipid profile"),
        ("triglyceride", "Serum triglycerides", "Lipid profile"),
        ("low.density.lipoprotein.cholesterol", "LDL cholesterol", "Lipid profile"),
        ("high.density.lipoprotein.cholesterol", "HDL cholesterol", "Lipid profile"),
        ("lipoprotein", "Lipoprotein(a)", "Lipid profile"),
        ("apolipoprotein.A", "Apolipoprotein A", "Lipid profile"),
        ("apolipoprotein.B", "Apolipoprotein B", "Lipid profile"),
        ("glucose", "Day-one fasting/admission serum glucose", "Unresolved clinical variables"),
        ("free.triiodothyronine", "Serum free triiodothyronine (FT3)", "Unresolved clinical variables"),
        ("free.thyroxine", "Serum free thyroxine (FT4)", "Unresolved clinical variables"),
        ("thyroid.stimulating.hormone", "Serum thyroid stimulating hormone (TSH)", "Unresolved clinical variables"),
        # Blood Gas Measurements
        ("pH", "Arterial blood pH", "Blood gas measurements"),
        ("standard.residual.base", "Standard base excess", "Blood gas measurements"),
        ("standard.bicarbonate", "Standard bicarbonate", "Blood gas measurements"),
        ("actual.bicarbonate", "Actual bicarbonate", "Blood gas measurements"),
        ("total.carbon.dioxide", "Total blood CO2", "Blood gas measurements"),
        ("oxygen.saturation", "Arterial oxygen saturation", "Blood gas measurements"),
        ("partial.oxygen.pressure", "Arterial partial oxygen pressure (PaO2)", "Blood gas measurements"),
        ("partial.pressure.of.carbon.dioxide", "Arterial partial CO2 pressure (PaCO2)", "Blood gas measurements"),
        ("methemoglobin", "Blood methemoglobin percentage", "Blood gas measurements"),
        ("reduced.hemoglobin", "Reduced hemoglobin percentage", "Blood gas measurements"),
        ("carboxyhemoglobin", "Carboxyhemoglobin percentage", "Blood gas measurements"),
        ("oxyhemoglobin", "Oxyhemoglobin percentage", "Blood gas measurements"),
        ("fio2", "Fraction of inspired oxygen during blood gas test", "Blood gas measurements"),
        ("lactate", "Blood lactate concentration", "Blood gas measurements"),
    )
    for orig, meaning, cat in day_one_labs:
        entries.append(
            _pub(
                orig,
                f"{meaning} (day-one laboratory panel)",
                "Methods & Data Records — Laboratory Findings",
                _STMT_DAY_ONE_LAB,
                "DAY_ONE_LABORATORY",
                "Calendar day one of hospital admission (NOT guaranteed hour-zero or rolling 24h)",
                "HIGH",
                "ELIGIBLE_CONFIRMED",
                "Publication states laboratory findings were obtained on day one of admission; eligible for FS-B admission-day assessment set.",
                "FS_B_MAIN",
                cat,
            )
        )

    # 5. Acute In-Hospital Conditions, Echocardiography & Inpatient Interventions (HELD -> FS-C conditional sensitivity ONLY)
    held_in_hosp = (
        (
            "acute.renal.failure",
            "Acute renal failure / AKI diagnosis; may reflect acute complication developing later during hospitalization rather than baseline status.",
            "Comorbidities",
            "Methods & Data Records — Comorbidities / In-Hospital Events",
            _STMT_IN_HOSP_ACUTE_OR_TX,
        ),
        (
            "type.II.respiratory.failure",
            "Type II respiratory failure; acute respiratory decompensation may occur later during hospitalization.",
            "Heart failure characteristics",
            "Methods & Data Records — Clinical Complications",
            _STMT_IN_HOSP_ACUTE_OR_TX,
        ),
        (
            "LVEF",
            "Left ventricular ejection fraction (%) from inpatient echocardiography.",
            "Cardiac function",
            "Data Records — Echocardiography",
            _STMT_IN_HOSP_ECHO,
        ),
        (
            "left.ventricular.end.diastolic.diameter.LV",
            "Left ventricular end-diastolic diameter (LVEDD) from inpatient echocardiography.",
            "Cardiac function",
            "Data Records — Echocardiography",
            _STMT_IN_HOSP_ECHO,
        ),
        (
            "mitral.valve.EMS",
            "Mitral valve peak E-wave velocity from inpatient echocardiography.",
            "Cardiac function",
            "Data Records — Echocardiography",
            _STMT_IN_HOSP_ECHO,
        ),
        (
            "mitral.valve.AMS",
            "Mitral valve peak A-wave velocity from inpatient echocardiography.",
            "Cardiac function",
            "Data Records — Echocardiography",
            _STMT_IN_HOSP_ECHO,
        ),
        (
            "EA",
            "Mitral E/A ratio from inpatient echocardiography.",
            "Cardiac function",
            "Data Records — Echocardiography",
            _STMT_IN_HOSP_ECHO,
        ),
        (
            "tricuspid.valve.return.velocity",
            "Tricuspid regurgitation velocity from inpatient echocardiography.",
            "Cardiac function",
            "Data Records — Echocardiography",
            _STMT_IN_HOSP_ECHO,
        ),
        (
            "tricuspid.valve.return.pressure",
            "Tricuspid regurgitation pressure gradient from inpatient echocardiography.",
            "Cardiac function",
            "Data Records — Echocardiography",
            _STMT_IN_HOSP_ECHO,
        ),
        (
            "respiratory.support",
            "Inpatient respiratory support / mechanical ventilation intervention.",
            "Treatment and medication information",
            "Data Records — Inpatient Treatments",
            _STMT_IN_HOSP_ACUTE_OR_TX,
        ),
        (
            "oxygen.inhalation",
            "Supplemental oxygen inhalation therapy recorded during hospitalization.",
            "Treatment and medication information",
            "Data Records — Inpatient Treatments",
            _STMT_IN_HOSP_ACUTE_OR_TX,
        ),
    )
    for orig, meaning, cat, sec, stmt in held_in_hosp:
        entries.append(
            _pub(
                orig,
                meaning,
                sec,
                stmt,
                "IN_HOSPITAL_UNSPECIFIED",
                "Unverified inpatient timing (may occur after Day 1 baseline or reflect treatment response)",
                "MEDIUM",
                "HOLD_TIMING_VERIFICATION",
                "Excluded from FS-A and FS-B primary sets due to unverified admission-day timing; evaluated only as held candidate in FS-C conditional sensitivity specification.",
                "FS_C_HELD",
                cat,
            )
        )

    # 6. Unresolved Administrative Timing (visit.times — barred from ALL feature sets including FS-C)
    entries.append(
        _pub(
            "visit.times",
            "Number of hospital visits recorded on front sheet; unclear whether strictly historical pre-index or cumulative across study window.",
            "Methods — Data Extraction (Front Sheet)",
            "Front-sheet hospital visit count lacks verified temporal truncation prior to the index admission.",
            "UNRESOLVED_TIMING",
            "Unverified (potential future utilization leakage if cumulative across 2016-2019)",
            "HIGH",
            "HOLD_TIMING_VERIFICATION",
            "Strictly barred from FS-A, FS-B, and FS-C unless pre-index temporal truncation is independently verified.",
            "HELD",
            "Hospital admission information",
        )
    )

    # 7. Identifiers, Discharge, and Post-Discharge Outcomes
    entries.append(
        _pub(
            "inpatient.number",
            "Unique patient identifier",
            "Data Records — Identifiers",
            "Unique patient key used strictly for identity, grouping, and traceability.",
            "PRE_ADMISSION_HISTORY",
            "Identifier (prohibited as predictor)",
            "HIGH",
            "EXCLUDED_IDENTIFIER",
            "Retained exclusively for patient-grouped splitting and traceability.",
            "EXCLUDED",
            "Identifiers",
        )
    )
    entries.append(
        _pub(
            "admission.date",
            "Hospital admission calendar date (quasi-identifier)",
            "Methods — Data Extraction (Front Sheet)",
            _STMT_FRONT_SHEET,
            "ADMISSION_BASELINE",
            "Quasi-identifier calendar date (prohibited from predictor matrix)",
            "HIGH",
            "EXCLUDED_IDENTIFIER",
            "Calendar dates risk memorization and temporal leakage; excluded as model predictor.",
            "EXCLUDED",
            "Administrative variables",
        )
    )
    for orig, meaning, dec in (
        ("DestinationDischarge", "Discharge destination (Home, HealthcareFacility, Unknown, Died)", "EXCLUDED_OUTCOME_PROXY"),
        ("discharge.department", "Hospital department at discharge", "EXCLUDED_TEMPORAL_LEAKAGE"),
        ("dischargeDay", "Length of hospital stay in days", "EXCLUDED_TEMPORAL_LEAKAGE"),
    ):
        entries.append(
            _pub(
                orig,
                meaning,
                "Methods & Data Records — Discharge Information",
                _STMT_DISCHARGE,
                "AT_DISCHARGE",
                "Hospital discharge (strictly post-admission)",
                "HIGH",
                dec,
                "Discharge-stage variable unavailable at admission-day baseline assessment.",
                "EXCLUDED",
                "Discharge information",
            )
        )

    for orig, meaning, dec in (
        ("outcome.during.hospitalization", "In-hospital clinical outcome (Alive, Dead, DischargeAgainstOrder)", "EXCLUDED_OUTCOME"),
        ("re.admission.within.28.days", "Primary dataset-defined 28-day readmission outcome", "EXCLUDED_OUTCOME"),
        ("re.admission.within.3.months", "3-month readmission outcome", "EXCLUDED_OUTCOME"),
        ("re.admission.within.6.months", "6-month readmission outcome", "EXCLUDED_OUTCOME"),
        ("death.within.28.days", "28-day mortality outcome", "EXCLUDED_OUTCOME"),
        ("death.within.3.months", "3-month mortality outcome", "EXCLUDED_OUTCOME"),
        ("death.within.6.months", "6-month mortality outcome", "EXCLUDED_OUTCOME"),
        ("return.to.emergency.department.within.6.months", "6-month emergency department return outcome", "EXCLUDED_OUTCOME"),
        ("time.of.death..days.from.admission.", "Days from admission to death", "EXCLUDED_TEMPORAL_LEAKAGE"),
        ("re.admission.time..days.from.admission.", "Days from admission to readmission", "EXCLUDED_TEMPORAL_LEAKAGE"),
        ("time.to.emergency.department.within.6.months", "Days to emergency department return", "EXCLUDED_TEMPORAL_LEAKAGE"),
        ("follow.up.status", "Post-discharge follow-up status", "EXCLUDED_TEMPORAL_LEAKAGE"),
    ):
        entries.append(
            _pub(
                orig,
                meaning,
                "Methods & Data Records — External Follow-Up Outcomes",
                _STMT_OUTCOME_FOLLOWUP,
                "POST_DISCHARGE",
                "Post-prediction outcome or follow-up timing",
                "HIGH",
                dec,
                "Target outcome, competing mortality, or post-prediction timing column; prohibited from predictors.",
                "EXCLUDED",
                "Outcomes and follow-up",
            )
        )

    return dict(entries)


PUBLICATION_EVIDENCE_REGISTRY: dict[str, PublicationTimingEvidence] = _build_registry()


def lookup_publication_evidence(column_name: str) -> PublicationTimingEvidence | None:
    """Lookup exact variable-level publication timing evidence without heuristic guessing."""
    norm = normalize_identifier_name(column_name)
    return PUBLICATION_EVIDENCE_REGISTRY.get(norm)


def export_feature_timing_evidence_register(
    records: list[PublicationTimingEvidence] | list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Write FEATURE_TIMING_EVIDENCE_REGISTER.csv with all 11 required evidence columns."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        r.to_dict() if isinstance(r, PublicationTimingEvidence) else r
        for r in records
    ]
    cols = [
        "original_variable_name",
        "clinical_meaning",
        "evidence_source",
        "doi_or_url",
        "publication_section",
        "supporting_timing_statement",
        "documented_measurement_window",
        "earliest_justified_availability",
        "evidence_confidence",
        "eligibility_decision",
        "scientific_rationale",
    ]
    df = pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
    df.to_csv(output_path, index=False, encoding="utf-8")
    return output_path
