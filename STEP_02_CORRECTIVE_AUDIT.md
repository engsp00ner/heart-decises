# Step 02 — Final Corrective Audit Report

**Project:** Heart Failure Readmission Prediction  
**Phase:** Step 02 — Dataset Inspection and Validation (Final Corrective Audit)  
**Date:** 2026-11-19  
**Data Governance Compliance:** Zero restricted Zigong Heart Failure Dataset v1.3 records or local restricted output files (`reports/phase_02/local/`, `results/phase_02/tables/`, `results/phase_02/figures/`) were opened, inspected, or transmitted during this corrective audit.

---

## 1. Issues Identified & Root Causes

| # | Audit Domain | Issue Identified | Root Cause in Prior Implementation |
| :---: | :--- | :--- | :--- |
| **1** | **Patient Identity** | `inpatient.number` was heuristically labeled a hospitalization-only identifier (`hospitalization_identifier_candidate`), triggering `MAJOR_LIMITATION_HOSPITALIZATION_ID_ONLY` despite the official dictionary defining it as `"The patient unique ID"`. | `_potential_identifier_status()` in `dictionary_schema.py` checked column-name substrings (`"inpatient_number"`) without consulting the dictionary definition, and `identity_integrity.py` also conflated 1:N medication table repetitions with patient multiplicity. |
| **2** | **Primary Outcome Temporal Definition** | `re.admission.within.28.days` follow-up origin was inferred inconsistently from timing column names/metadata rather than verified against `re.admission.time..days.from.admission.` and `dischargeDay`, leaving admission-origin vs discharge-origin ambiguity unquantified. | `_infer_follow_up_origin()` concatenated `definition` and `timing` blindly, and Stage F lacked an empirical admission-origin ($T_{\text{adm}} \le 28$) vs discharge-origin ($0 \le T_{\text{adm}} - \text{dischargeDay} \le 28$) diagnostic. |
| **3** | **In-Hospital Outcome Encoding** | `outcome.during.hospitalization` was parsed through a binary-only alive/death filter, silently treating multicategorical outcomes (such as `DischargeAgainstOrder` or facility transfers) as unrecognized codes (`unrecognized_code_count`). | `_decode_binary_series()` assumed every hospitalization outcome was dichotomous `{0, 1}` rather than parsing the documented multicategorical clinical dispositions explicitly. |
| **4** | **Cross-Horizon Consistency** | Contradictions between 28-day, 3-month, and 6-month readmission labels lacked full $2 \times 2$ contingency evidence, formal justification of cumulative nesting, and diagnostic cross-tabulation against mortality or alternative discharge. | `_cross_horizon_pair_check()` computed only `contradiction_count` and `early_positive_late_missing_count` without checking empirical cumulative overlap (`both_positive_1_1`), intervening mortality, or alternative discharge status. |
| **5** | **Clinical Dictionary & Leakage Classification** | Comorbidities (e.g., `liver.disease`, `congestive.heart.failure`), labs (`prothrombin.time`, `white.blood.cell`), and administrative fields were misclassified or missing embedded units/timing, and audit tables lacked separate evidence/confidence fields. | `_match_dictionary_category()` scanned timing phrases (`"at admission"`) as `Hospitalization information` and placed `Laboratory tests` / `Cardiac function` keyword scans ahead of `Comorbidities`; `parse_data_dictionaries()` also ignored units/timing embedded in definitions. |
| **6** | **Data Quality Review** | Valid descriptive categorical strings (e.g., `Emergency`/`Non-emergency`), low-prevalence clinical comorbidities, right-skewed biomarker tails (`>3×IQR`), and wide physiological biomarker spans (`>1000×`) were over-flagged as binary/data/unit errors; short alias `"hr"` even matched `"prothrombin"`. | `quality.py` lacked `finding_interpretation`, flagged all 2-level non-`{0,1}` text columns as `UNEXPECTED_BINARY_ENCODING`, lacked skewness context, used substring matching in `_match_clinical_rule()`, and used `MEDIUM` severity for zero-variance comorbidities and dynamic-range spans. |

---

## 2. Corrections Implemented

### 2.1 Patient Identity Correction (`config.py`, `dictionary_schema.py`, `identity_integrity.py`, `configs/*.yaml`)
- Added `IdentityConfig` (`prioritize_dictionary_semantics`, `dictionary_patient_id_overrides`, `patient_id_definition_patterns`) to `config.py` and `configs/phase_02*.yaml`.
- Updated `_potential_identifier_status()` in `dictionary_schema.py` to prioritize dictionary definitions (e.g., `"The patient unique ID"` -> `"dictionary_verified_patient_identifier"`) before falling back to column-name heuristics.
- Updated `identity_integrity.py` to distinguish `"patient_id_dictionary_verified"` (`dictionary_confirmed`) from `"episode_or_admission_id_candidate"` (`column_name_heuristic`), compute `observed_uniqueness_in_table` and `observed_primary_table_id_unique`, exclude `medication_table` 1:N multiplicities from clinical repeat-patient counts, and document the distinction between **observed row uniqueness** and **underlying longitudinal patient-identity assumptions** (`distinction_note`).

### 2.2 Primary Outcome Temporal Definition (`outcomes.py`)
- Updated `_infer_follow_up_origin()` to inspect strictly the variable's own dictionary `definition` rather than guessing from `re.admission.time..days.from.admission.`, outputting `"AMBIGUOUS_IN_DICTIONARY_ORIGIN_UNSPECIFIED"` whenever the definition does not state admission vs discharge origin.
- Implemented `_evaluate_readmission_temporal_consistency()` comparing **Admission-Origin** ($0 \le T_{\text{adm}} \le 28$ vs $T_{\text{adm}} > 28$) and **Discharge-Origin** ($0 \le T_{\text{adm}} - L_{\text{stay}} \le 28$ vs $> 28$ vs $< 0$) hypotheses using paired `re.admission.time..days.from.admission.` and `dischargeDay` values, plus negative-label audits and timing quartiles.
- Explicitly preserved `re.admission.within.28.days` unaltered and strictly maintained the 28-day horizon.

### 2.3 Multicategorical In-Hospital Outcome Encoding (`outcomes.py`, `reporting.py`, `tables.py`)
- Implemented `_audit_multicategorical_in_hospital_outcome()` parsing `outcome.during.hospitalization` into four explicit groups without binary coercion:
  1. `alive_at_discharge`
  2. `in_hospital_death`
  3. `transfer_or_alternative_discharge` (captures `DischargeAgainstOrder`, DAMA/AMA, facility transfers)
  4. `unknown_or_unsupported_category`
- Added `alternative_discharge_count`, `category_breakdown`, and a 4-group cross-tabulation against `re.admission.within.28.days` (`1`, `0`, `missing`) in `outcome_validation_report.md` without excluding any patients.

### 2.4 Cross-Horizon Outcome Consistency Diagnostics (`outcomes.py`, `reporting.py`)
- Replaced simple contradiction counting with `_diagnose_cross_horizon_consistency()`, reporting complete $2 \times 2$ + missingness counts (`both_positive_1_1`, `contradiction_early1_late0`, `late_only_early0_late1`, `both_negative_0_0`, `early_positive_late_missing_count`), definition-based and empirical justification (`CUMULATIVE_NESTING_SUPPORTED_EMPIRICALLY_AND_BY_NAMING`), and discordant-row diagnostics (intervening mortality at 28d/3m/6m/in-hospital, alternative discharge, and timing summary).
- Preserved all original labels unaltered and documented implications for primary vs secondary outcomes.

### 2.5 Clinical Dictionary & Leakage Classification (`dictionary_schema.py`, `leakage.py`, `reporting.py`, `tables.py`, `pipeline.py`)
- Added embedded unit (`mmHg`, `10^9/L`, `kg/m2`, `seconds`, `umol/L`, `mmol/L`, etc.) and embedded timing extraction in `parse_data_dictionaries()`.
- Refined `_match_text_category()` so timing qualifiers (`at admission`, `at hospital discharge`, etc.) are stripped *after* identifier/outcome/follow-up/discharge/hospitalization checks and *before* biomarker/comorbidity checks, ordered `Comorbidities` (all Charlson conditions including `liver.disease`, `congestive.heart.failure`, `leukemia`) ahead of `Laboratory tests` and `Cardiac function`, and expanded `Laboratory tests` terminology.
- Separated and exported all **8 required fields** across `schema_audit`, `leakage_candidates.csv`, `data_dictionary_audit.csv`, `feature_inventory.csv`, `table_03`, and `table_08`: `clinical_category`, `variable_type`, `documented_measurement_timing`, `identifier_status`, `outcome_status`, `potential_leakage_status`, `evidence_source`, and `confidence_level`.

### 2.6 Data Quality Review (`quality.py`, `config.py`, `reporting.py`, `tables.py`)
- Added `finding_interpretation` to `DataQualityIssue` and exported it in `data_quality_issues.csv` and `table_07`.
- Reclassified constant/near-constant clinical features (`Comorbidities`, `Medical history`, `Clinical assessments`, `Laboratory tests`, `Medication information`) as `INFO` (`LOW_PREVALENCE_OR_ZERO_VARIANCE_CLINICAL_OBSERVATION_NOT_DATA_ERROR`).
- Stopped flagging valid descriptive categorical encodings (e.g., `Emergency`/`Non-emergency`) as binary errors; restricted `NON_STANDARD_CATEGORICAL_OR_BINARY_ENCODING` to mixed numeric/text boolean tokens or documented `0/1` violations.
- Added sample skewness (`scipy.stats.skew`) and non-error interpretation (`HEAVY_TAILED_BIOMARKER_OR_STATISTICAL_TAIL_NOT_DATA_ERROR`) to `STATISTICAL_EXTREME_VALUE`.
- Differentiated inline unit text contamination (`HIGH` severity) from wide dynamic biomarker spans (`p99/p01 > 1000`, `INFO` severity / `LOW` confidence: `WIDE_DYNAMIC_RANGE_BIOMARKER_NOT_AUTOMATIC_UNIT_ERROR`).
- Fixed `_match_clinical_rule()` to use full token-boundary matching (`_matches_alias_token`) and added `"dischargeday"` to `length_of_stay` aliases.

---

## 3. Regression Tests Added & Verification Results

- **Fixture Upgrades (`scripts/create_synthetic_fixtures.py`):** Updated `synthetic_zigong` with official `"The patient unique ID"` dictionary text, `dischargeDay`, `DestinationDischarge`, `admission.way`, `liver.disease`, `congestive.heart.failure`, `leukemia`, `prothrombin.time`, `white.blood.cell` (embedded `10^9/L`), `DischargeAgainstOrder`, wide BNP span, and admission-vs-discharge temporal test cases, plus `unique_dictionary_patient_id` and `episode_id_only` edge cases.
- **New Regression Suite (`tests/test_corrective_audit_regressions.py`):** Added 6 dedicated regression tests (`test_issue_1_*` through `test_issue_6_*`) alongside updated assertions in `test_inventory.py`, `test_identity_integrity.py`, `test_outcomes.py`, and `test_quality.py`.
- **Executed Verification:**
  - `.venv\Scripts\pytest.exe -v`: **23 / 23 PASSED in 14.63s** (`0` failed, `0` skipped).
  - `.venv\Scripts\python.exe scripts\run_phase_02.py --config configs\phase_02_synthetic.yaml`: exited `0`, `Inputs unmodified: True`, generated 10 synthetic reports, 8 synthetic CSV tables, and 12 watermarked synthetic figures (`PNG` 300 DPI + `SVG`).

---

## 4. Remaining Scientific Uncertainties (Actual Dataset — Pending Local Audit Re-Run)

Until the researcher executes the updated corrective pipeline offline on the real Zigong v1.3 files and inspects `reports/phase_02/local/`, the following actual-dataset scientific questions remain unresolved:
1. Whether `inpatient.number` in the actual `dat.csv` exhibits 100% observed row uniqueness (`observed_primary_table_id_unique == True`), zero missing IDs, and zero duplicate rows—and what assumption links `inpatient.number` to distinct individuals if readmissions occurred at Zigong Fourth People's Hospital.
2. Whether empirical paired `re.admission.time..days.from.admission.` and `dischargeDay` values in the actual dataset support admission-origin, discharge-origin, or mixed/discordant coding for `re.admission.within.28.days`.
3. The exact observed counts of `DischargeAgainstOrder`, transfers, and any remaining unrecognized categories in `outcome.during.hospitalization`.
4. The exact counts and mortality/discharge overlap diagnostics for any contradictions between 28-day, 3-month, and 6-month readmission labels in the actual data.
5. Confirmed pre-discharge vs discharge-time measurement timing for every candidate clinical lab, vital, comorbidity, and administrative field before Step 03 screening.

---

## 5. Offline Human Execution Command (Actual Restricted Dataset)

Run the following command **offline on your protected local machine** (with the raw Zigong v1.3 directory stored outside AI-indexed workspaces):

```powershell
cd F:\EngBoushra\PHD\ML\research-v3\heart-failure-research
.\.venv\Scripts\python.exe scripts\run_phase_02.py --config configs\phase_02.yaml --data-dir "<EXTERNAL_PROTECTED_ZIGONG_V1_3_DIR>"
```

Inspect the updated local outputs in `reports/phase_02/local/` (`dataset_validation_report.md`, `outcome_validation_report.md`, `identifier_audit.csv`, `data_dictionary_audit.csv`, `leakage_candidates.csv`, `data_quality_issues.csv`, `execution_manifest.json`) and `results/phase_02/` (`tables/`, `figures/`).

---

## 6. Readiness Verdicts

- **Software Validation Verdict:** **`GO`** — All 6 corrective audit issues are resolved in code, verified by 23/23 passing automated tests (`14.63s`) and full synthetic execution (`Inputs unmodified: True`).
- **Actual Dataset Validation Verdict:** **`REVISE / PENDING LOCAL RE-EXECUTION OF CORRECTIVE AUDIT`** — Synthetic verification does **not** constitute validation of the restricted clinical dataset. Step 03 remains **HELD** until offline execution of the corrected pipeline completes and the researcher adjudicates the temporal origin, multicategorical hospitalization outcome handling, cross-horizon consistency, and predictor timing findings locally.
