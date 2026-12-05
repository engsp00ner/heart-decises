"""Explicit clinical feature data type registry and redundancy metadata (development-only inspection)."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from cohort_definition.clinical_taxonomy import get_redundancy_group
from dataset_inspection.dictionary_schema import normalize_identifier_name

SUPPORTED_CLINICAL_TYPES = (
    "continuous_numeric",
    "integer_count",
    "binary_categorical",
    "nominal_categorical",
    "ordinal_categorical",
    "derived_clinical_score",
    "other_documented",
)

# Explicit clinical type and coding conventions grounded in Zhang et al. (2021) / Zigong v1.3
KNOWN_CLINICAL_TYPE_REGISTRY: dict[str, dict[str, Any]] = {
    # Demographics & admission logistics
    "age": {"type": "continuous_numeric", "allowed": "Numeric years [0, 120]", "ordinal_order": []},
    "agecat": {
        "type": "ordinal_categorical",
        "allowed": "Ordered age strata e.g. (21,29], ..., (79,89], (89,110]",
        "ordinal_order": ["(0,19]", "(19,29]", "(29,39]", "(39,49]", "(49,59]", "(59,69]", "(69,79]", "(79,89]", "(89,110]"],
    },
    "gender": {"type": "binary_categorical", "allowed": "Male / Female", "ordinal_order": []},
    "occupation": {"type": "nominal_categorical", "allowed": "Occupation category", "ordinal_order": []},
    "admission_way": {"type": "nominal_categorical", "allowed": "Emergency / Non-emergency", "ordinal_order": []},
    "admission_ward": {"type": "nominal_categorical", "allowed": "Initial admission ward", "ordinal_order": []},
    # Heart failure severity & neurological ordinal assessments
    "type_of_heart_failure": {"type": "nominal_categorical", "allowed": "Left / Right / Both", "ordinal_order": []},
    "nyha_cardiac_function_classification": {
        "type": "ordinal_categorical",
        "allowed": "I < II < III < IV",
        "ordinal_order": ["I", "II", "III", "IV"],
    },
    "killip_grade": {
        "type": "ordinal_categorical",
        "allowed": "I < II < III < IV",
        "ordinal_order": ["I", "II", "III", "IV"],
    },
    "consciousness": {"type": "nominal_categorical", "allowed": "Consciousness state category", "ordinal_order": []},
    "eye_opening": {"type": "ordinal_categorical", "allowed": "1 < 2 < 3 < 4", "ordinal_order": ["1", "2", "3", "4"]},
    "verbal_response": {"type": "ordinal_categorical", "allowed": "1 < 2 < 3 < 4 < 5", "ordinal_order": ["1", "2", "3", "4", "5"]},
    "movement": {"type": "ordinal_categorical", "allowed": "1 < 2 < 3 < 4 < 5 < 6", "ordinal_order": ["1", "2", "3", "4", "5", "6"]},
    # Derived clinical scores & counts
    "cci_score": {"type": "derived_clinical_score", "allowed": "Non-negative integer/score", "ordinal_order": []},
    "gcs": {"type": "derived_clinical_score", "allowed": "Integer total 3..15", "ordinal_order": []},
    "glasgow_coma_scale": {"type": "derived_clinical_score", "allowed": "Integer total 3..15", "ordinal_order": []},
    "bmi": {"type": "derived_clinical_score", "allowed": "kg/m^2 derived from weight / height^2", "ordinal_order": []},
    "mean_arterial_pressure": {"type": "derived_clinical_score", "allowed": "mmHg derived from SBP & DBP", "ordinal_order": []},
    "map": {"type": "derived_clinical_score", "allowed": "mmHg derived from SBP & DBP", "ordinal_order": []},
    "glomerular_filtration_rate": {"type": "derived_clinical_score", "allowed": "mL/min/1.73m^2 derived from creatinine, age, sex", "ordinal_order": []},
    "white_globulin_ratio": {"type": "derived_clinical_score", "allowed": "Albumin/globulin ratio", "ordinal_order": []},
    "glutamic_acid_aminotransferase_ratio": {"type": "derived_clinical_score", "allowed": "AST/ALT ratio", "ordinal_order": []},
    "creatine_kinase_isoenzyme_to_creatine_kinase": {"type": "derived_clinical_score", "allowed": "CK-MB/CK ratio", "ordinal_order": []},
    # Continuous anthropometrics & vitals
    "height": {"type": "continuous_numeric", "allowed": "m or cm", "ordinal_order": []},
    "weight": {"type": "continuous_numeric", "allowed": "kg", "ordinal_order": []},
    "body_temperature": {"type": "continuous_numeric", "allowed": "Celsius", "ordinal_order": []},
    "temperature": {"type": "continuous_numeric", "allowed": "Celsius", "ordinal_order": []},
    "pulse": {"type": "continuous_numeric", "allowed": "bpm", "ordinal_order": []},
    "heart_rate": {"type": "continuous_numeric", "allowed": "bpm", "ordinal_order": []},
    "respiration": {"type": "continuous_numeric", "allowed": "breaths/min", "ordinal_order": []},
    "systolic_blood_pressure": {"type": "continuous_numeric", "allowed": "mmHg", "ordinal_order": []},
    "diastolic_blood_pressure": {"type": "continuous_numeric", "allowed": "mmHg", "ordinal_order": []},
    "spo2": {"type": "continuous_numeric", "allowed": "[0, 100] %", "ordinal_order": []},
}

# Binary chronic comorbidities
_BINARY_COMORBIDITIES = (
    "myocardial_infarction",
    "congestive_heart_failure",
    "peripheral_vascular_disease",
    "cerebrovascular_disease",
    "dementia",
    "chronic_obstructive_pulmonary_disease",
    "copd",
    "connective_tissue_disease",
    "peptic_ulcer_disease",
    "diabetes",
    "moderate_to_severe_chronic_kidney_disease",
    "chronic_kidney_disease",
    "hemiplegia",
    "leukemia",
    "malignant_lymphoma",
    "solid_tumor",
    "liver_disease",
    "aids",
    "hypertension",
    "atrial_fibrillation",
    "diabetes_comorbidity",
)
for _b in _BINARY_COMORBIDITIES:
    KNOWN_CLINICAL_TYPE_REGISTRY[_b] = {
        "type": "binary_categorical",
        "allowed": "0=No, 1=Yes",
        "ordinal_order": [],
    }

# Continuous day-one laboratory panels
_CONTINUOUS_LABS = (
    "white_blood_cell", "red_blood_cell", "hemoglobin", "hematocrit",
    "mean_corpuscular_volume", "mean_hemoglobin_volume", "mean_hemoglobin_concentration",
    "platelet", "mean_platelet_volume", "platelet_distribution_width", "platelet_hematocrit",
    "neutrophil_ratio", "neutrophil_count", "lymphocyte_ratio", "lymphocyte_count",
    "monocyte_ratio", "monocyte_count", "eosinophil_ratio", "eosinophil_count",
    "basophil_ratio", "basophil_count", "red_blood_cell_distribution_width_sd",
    "red_blood_cell_distribution_width_cv", "nucleated_red_blood_cell_ratio",
    "nucleated_red_blood_cell_count", "prothrombin_time", "prothrombin_time_ratio",
    "international_normalized_ratio", "prothrombin_activity",
    "activated_partial_thromboplastin_time", "thrombin_time", "fibrinogen", "d_dimer",
    "creatinine_enzymatic_method", "urea", "uric_acid", "cystatin",
    "sodium", "potassium", "chloride", "calcium", "free_calcium", "magnesium",
    "phosphorus", "carbon_dioxide_binding_capacity", "anion_gap",
    "albumin", "globulin", "total_protein", "total_bilirubin", "direct_bilirubin",
    "indirect_bilirubin", "total_bile_acid", "alanine_aminotransferase",
    "glutamic_pyruvic_transaminase", "aspartate_aminotransferase",
    "glutamic_oxalacetic_transaminase", "alkaline_phosphatase", "glutamyltranspeptidase",
    "gamma_glutamyl_transpeptidase", "cholinesterase", "lactate_dehydrogenase",
    "hydroxybutyrate_dehydrogenase", "adenosine_deaminase", "nucleotidase", "fucosidase",
    "bnp", "brain_natriuretic_peptide", "nt_probnp", "high_sensitivity_troponin",
    "troponin", "creatine_kinase", "creatine_kinase_isoenzyme", "myoglobin", "homocysteine",
    "high_sensitivity_c_reactive_protein", "c_reactive_protein", "procalcitonin",
    "total_cholesterol", "cholesterol", "triglyceride",
    "low_density_lipoprotein_cholesterol", "high_density_lipoprotein_cholesterol",
    "lipoprotein", "apolipoprotein_a", "apolipoprotein_b",
    "glucose", "free_triiodothyronine", "free_thyroxine", "thyroid_stimulating_hormone",
    "ph", "standard_residual_base", "standard_bicarbonate", "actual_bicarbonate",
    "total_carbon_dioxide", "oxygen_saturation", "partial_oxygen_pressure",
    "partial_pressure_of_carbon_dioxide", "methemoglobin", "reduced_hemoglobin",
    "carboxyhemoglobin", "oxyhemoglobin", "fio2", "lactate",
)
for _lab in _CONTINUOUS_LABS:
    KNOWN_CLINICAL_TYPE_REGISTRY[_lab] = {
        "type": "continuous_numeric",
        "allowed": "Continuous laboratory measurement",
        "ordinal_order": [],
    }

WP01_EXTRA_REDUNDANCY_RULES: tuple[tuple[str, tuple[str, ...], str], ...] = (
    (
        "AGE_REPRESENTATION_GROUP",
        ("age", "agecat"),
        "age and ageCat encode continuous vs stratified age; preserve both with group metadata.",
    ),
    (
        "HEMATOLOGY_RBC_GROUP",
        ("red_blood_cell", "hemoglobin", "hematocrit", "mean_corpuscular_volume", "mean_hemoglobin_volume", "mean_hemoglobin_concentration"),
        "Red cell indices (Hgb, Hct, MCV, MCH, MCHC) are physiologically and mathematically coupled.",
    ),
    (
        "HEMATOLOGY_WBC_DIFF_GROUP",
        ("white_blood_cell", "neutrophil_ratio", "neutrophil_count", "lymphocyte_ratio", "lymphocyte_count", "monocyte_ratio", "monocyte_count", "eosinophil_ratio", "eosinophil_count", "basophil_ratio", "basophil_count"),
        "Leukocyte absolute counts equal WBC * differential ratios.",
    ),
    (
        "HEMATOLOGY_PLATELET_GROUP",
        ("platelet", "mean_platelet_volume", "platelet_distribution_width", "platelet_hematocrit"),
        "Plateletcrit (PCT) and platelet indices are derived from platelet count and volume distribution.",
    ),
    (
        "LIVER_PROTEIN_BILIRUBIN_GROUP",
        ("total_protein", "albumin", "globulin", "white_globulin_ratio", "total_bilirubin", "direct_bilirubin", "indirect_bilirubin"),
        "Total protein = albumin + globulin; total bilirubin = direct + indirect bilirubin.",
    ),
    (
        "LIVER_ENZYME_GROUP",
        ("alanine_aminotransferase", "glutamic_pyruvic_transaminase", "aspartate_aminotransferase", "glutamic_oxalacetic_transaminase", "glutamic_acid_aminotransferase_ratio"),
        "ALT/AST and AST/ALT ratio share deterministic quotient relationships.",
    ),
    (
        "CARDIAC_CK_GROUP",
        ("creatine_kinase", "creatine_kinase_isoenzyme", "creatine_kinase_isoenzyme_to_creatine_kinase"),
        "CK-MB/CK ratio derives from CK-MB and total CK.",
    ),
    (
        "LIPID_PANEL_GROUP",
        ("total_cholesterol", "cholesterol", "triglyceride", "low_density_lipoprotein_cholesterol", "high_density_lipoprotein_cholesterol", "apolipoprotein_a", "apolipoprotein_b"),
        "Lipid subfractions covary via Friedewald/lipoprotein transport relationships.",
    ),
    (
        "BLOOD_GAS_ACID_BASE_GROUP",
        ("ph", "standard_residual_base", "standard_bicarbonate", "actual_bicarbonate", "total_carbon_dioxide", "partial_pressure_of_carbon_dioxide", "carbon_dioxide_binding_capacity"),
        "Bicarbonate, pH, PaCO2, and base excess are coupled via Henderson-Hasselbalch equilibria.",
    ),
    (
        "BLOOD_GAS_OXYGEN_GROUP",
        ("oxygen_saturation", "partial_oxygen_pressure", "oxyhemoglobin", "reduced_hemoglobin", "spo2"),
        "Oxyhemoglobin, reduced hemoglobin, SpO2, and PaO2 reflect oxygenation status.",
    ),
)


def get_wp01_redundancy_group(norm_name: str) -> tuple[str, str]:
    """Return Phase 03 or extended WP01 clinical redundancy group and policy note."""
    grp, note = get_redundancy_group(norm_name)
    if grp != "NONE":
        return grp, note
    for group_name, tokens, gnote in WP01_EXTRA_REDUNDANCY_RULES:
        if any(norm_name == t or norm_name.startswith(t + "_") or norm_name.endswith("_" + t) for t in tokens):
            return group_name, gnote
    return "NONE", ""


@dataclass(frozen=True)
class FeatureTypeRecord:
    """Explicit clinical feature type and encoding specification."""

    feature_name: str
    normalized_name: str
    clinical_category: str
    in_fs_a: bool
    in_fs_b: bool
    clinical_data_type: str
    allowed_values_or_convention: str
    ordinal_order: tuple[str, ...]
    redundancy_group: str
    redundancy_note: str
    encoding_flag: str
    dev_observed_non_missing: int
    dev_observed_distinct: int

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["ordinal_order"] = "|".join(self.ordinal_order)
        return d


def _parse_numeric_list(series: pd.Series, prov_tokens: set[str]) -> tuple[list[float], list[str], int]:
    nums: list[float] = []
    non_missing_strs: list[str] = []
    unparseable = 0
    for raw in series.tolist():
        s = ("" if raw is None else str(raw)).strip()
        if s == "" or s.lower() in prov_tokens:
            continue
        non_missing_strs.append(s)
        try:
            v = float(s)
            if pd.notna(v):
                nums.append(v)
            else:
                unparseable += 1
        except ValueError:
            unparseable += 1
    return nums, non_missing_strs, unparseable


def build_feature_type_register(
    dev_df: pd.DataFrame,
    approved_fs_a: list[str],
    approved_fs_b: list[str],
    approval_register_rows: dict[str, dict[str, Any]],
    provisional_tokens: tuple[str, ...],
    phase04_dir: Path,
) -> tuple[list[FeatureTypeRecord], Path]:
    """Assign explicit clinical types using registry + development-only observed encodings (never holdout)."""
    prov = set(provisional_tokens)
    fs_a_set = set(approved_fs_a)
    records: list[FeatureTypeRecord] = []

    for col in approved_fs_b:
        norm = normalize_identifier_name(col)
        meta = approval_register_rows.get(col, {})
        cat = str(meta.get("clinical_category", "Unresolved clinical variables"))
        grp, rnote = get_wp01_redundancy_group(norm)

        nums, non_miss_strs, unparseable = _parse_numeric_list(dev_df[col], prov)
        distinct_strs = sorted(set(non_miss_strs))
        n_non_miss = len(non_miss_strs)
        n_distinct = len(distinct_strs)

        reg = KNOWN_CLINICAL_TYPE_REGISTRY.get(norm)
        if reg is not None:
            ctype = reg["type"]
            allowed = reg["allowed"]
            ord_order = tuple(reg["ordinal_order"])
            flag = "VERIFIED_REGISTRY_TYPE"
            if ctype == "ordinal_categorical" and norm == "agecat" and distinct_strs:
                # Sort age strata by lower bound integer deterministically while respecting observed dev strata
                def _age_key(s: str) -> tuple[int, str]:
                    m = re.search(r"(\d+)", s)
                    return (int(m.group(1)) if m else 999, s)
                ord_order = tuple(sorted(set(ord_order) | set(distinct_strs), key=_age_key))
            if n_non_miss == 0:
                flag = "ALL_MISSING_IN_DEVELOPMENT"
        else:
            # Conservative inference: NEVER assume low-cardinality integer codes are continuous!
            if n_non_miss == 0:
                ctype = "other_documented"
                allowed = "All missing in development split"
                ord_order = ()
                flag = "ALL_MISSING_IN_DEVELOPMENT"
            elif unparseable == 0 and len(nums) == n_non_miss:
                all_ints = all(float(v).is_integer() for v in nums)
                uniq_vals = sorted(set(nums))
                if set(uniq_vals) <= {0.0, 1.0} and len(uniq_vals) <= 2:
                    ctype = "binary_categorical"
                    allowed = "0 / 1 observed"
                    ord_order = ()
                    flag = "INFERRED_BINARY_CODE"
                elif all_ints and len(uniq_vals) <= 6:
                    ctype = "other_documented"
                    allowed = f"Low-cardinality integer codes ({len(uniq_vals)} unique); do not assume continuous"
                    ord_order = ()
                    flag = "UNCERTAIN_NUMERIC_CODE_REVIEW"
                elif all_ints:
                    ctype = "integer_count"
                    allowed = "Integer numeric values"
                    ord_order = ()
                    flag = "INFERRED_INTEGER_COUNT"
                else:
                    ctype = "continuous_numeric"
                    allowed = "Numeric decimal measurement"
                    ord_order = ()
                    flag = "INFERRED_CONTINUOUS"
            else:
                if n_distinct <= 2 and all(s.lower() in {"yes", "no", "true", "false", "male", "female", "0", "1"} for s in distinct_strs):
                    ctype = "binary_categorical"
                    allowed = " / ".join(distinct_strs)
                    ord_order = ()
                    flag = "INFERRED_BINARY_TEXT"
                else:
                    ctype = "nominal_categorical"
                    allowed = "Nominal string categories"
                    ord_order = ()
                    flag = "INFERRED_NOMINAL"

        records.append(
            FeatureTypeRecord(
                feature_name=col,
                normalized_name=norm,
                clinical_category=cat,
                in_fs_a=col in fs_a_set,
                in_fs_b=True,
                clinical_data_type=ctype,
                allowed_values_or_convention=allowed,
                ordinal_order=ord_order,
                redundancy_group=grp,
                redundancy_note=rnote,
                encoding_flag=flag,
                dev_observed_non_missing=n_non_miss,
                dev_observed_distinct=n_distinct,
            )
        )

    out_path = phase04_dir / "feature_type_register.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([r.to_dict() for r in records]).to_csv(out_path, index=False, encoding="utf-8")
    return records, out_path
