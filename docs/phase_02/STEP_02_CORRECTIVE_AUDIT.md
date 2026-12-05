# Step 02 — Final Corrective Audit Report

> Canonical copy stored alongside repository root `STEP_02_CORRECTIVE_AUDIT.md` and `reports/phase_02/review/STEP_02_CORRECTIVE_AUDIT.md`.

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

1. **Patient Identity Correction (`config.py`, `dictionary_schema.py`, `identity_integrity.py`, `configs/*.yaml`):** Dictionary semantics (`"The patient unique ID"`) now override column-name heuristics; added `observed_uniqueness_in_table`, `observed_primary_table_id_unique`, `identifier_evidence_source`, and `distinction_note` separating observed uniqueness from underlying patient-identity assumptions; excluded `1:N` medication records from clinical patient multiplicity.
2. **Primary Outcome Temporal Definition (`outcomes.py`):** Origin extracted strictly from the outcome's own definition (flagging `"AMBIGUOUS_IN_DICTIONARY_ORIGIN_UNSPECIFIED"` when unstated); added `_evaluate_readmission_temporal_consistency()` evaluating paired `re.admission.time..days.from.admission.` and `dischargeDay` without overwriting or reconstructing `re.admission.within.28.days`.
3. **Multicategorical In-Hospital Outcome Encoding (`outcomes.py`, `reporting.py`, `tables.py`):** Implemented `_audit_multicategorical_in_hospital_outcome()` separating `alive_at_discharge`, `in_hospital_death`, `transfer_or_alternative_discharge` (`DischargeAgainstOrder`, DAMA, transfers), and `unknown_or_unsupported_category` with 4-group cross-tabulation against 28-day readmission.
4. **Cross-Horizon Outcome Consistency (`outcomes.py`, `reporting.py`):** Added full $2 \times 2$ + missingness contingency diagnostics, cumulative-nesting justification, and discordant-row mortality/discharge/timing breakdowns without altering labels.
5. **Clinical Dictionary & Leakage Classification (`dictionary_schema.py`, `leakage.py`, `reporting.py`, `tables.py`, `pipeline.py`):** Added embedded unit & timing parsing, stripped timing phrases only for biomarker/comorbidity matching, prioritized `Comorbidities` before `Laboratory tests`/`Cardiac function`, expanded lab vocabularies, and exported all 8 separated audit fields (`clinical_category`, `variable_type`, `documented_measurement_timing`, `identifier_status`, `outcome_status`, `potential_leakage_status`, `evidence_source`, `confidence_level`).
6. **Data Quality Review (`quality.py`, `config.py`, `reporting.py`, `tables.py`):** Added `finding_interpretation`, reclassified clinical zero/near-zero variance features and `>1000x` biomarker spans to `INFO`, eliminated false `UNEXPECTED_BINARY_ENCODING` alerts on valid descriptive categories, added `scipy.stats.skew` context to `STATISTICAL_EXTREME_VALUE`, and enforced token-boundary matching in `_match_clinical_rule()`.

---

## 3. Verification, Offline Execution & Verdicts

- **Automated Tests:** `.venv\Scripts\pytest.exe -v` -> **23 / 23 PASSED in 14.63s** (`0` failed, `0` skipped).
- **Synthetic Pipeline:** `.venv\Scripts\python.exe scripts\run_phase_02.py --config configs\phase_02_synthetic.yaml` -> exit `0`, `Inputs unmodified: True`.
- **Offline Actual-Dataset Command:**
  ```powershell
  cd F:\EngBoushra\PHD\ML\research-v3\heart-failure-research
  .\.venv\Scripts\python.exe scripts\run_phase_02.py --config configs\phase_02.yaml --data-dir "<EXTERNAL_PROTECTED_ZIGONG_V1_3_DIR>"
  ```
- **Software Validation Verdict:** **`GO`**
- **Actual Dataset Validation Verdict:** **`REVISE / PENDING LOCAL RE-EXECUTION OF CORRECTIVE AUDIT`**
