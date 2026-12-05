# Step 03 Targeted Scientific Corrective Audit Report

**Project:** Heart Failure Readmission Prediction *(approved title preserved unchanged)*  
**Scope:** Corrective Software, Scientific, and Methodological Audit of Step 03  
**Governance:** Executed strictly on permissible source code, synthetic fixtures, and published Zhang et al. (2021) / PhysioNet `heart-failure-zigong/1.3` documentation (zero restricted data accessed).

---

## 1. Identified Methodological Problems & Root Causes

1. **Excessively Restrictive Feature Screening (`FS-A` vs `FS-B`):**
   - *Root Cause:* `feature_eligibility.py` relied primarily on explicit `Timing` strings inside `dataDictionary.csv`, failing to incorporate explicit variable-level timing documented in Zhang et al. (*Scientific Data* 2021). Consequently, stable front-sheet demographics (`age`, `ageCat`, `gender`) and admission-note comorbidities were misrouted when dictionary timing cells were blank, while `FS-A` and `FS-B` lacked a formal publication-supported baseline vs admission-day split.
2. **Instantaneous Triage Misinterpretation Risk:**
   - *Root Cause:* Prior prediction-time phrasing (`T_0 = admission` / `T_0 + 24h`) risked implying instantaneous hour-zero triage availability or verified rolling 24-hour timestamps, neither of which exists in Zigong v1.3 (`day of admission` / `day one` calendar granularity only).
3. **Inconsistent Acute Condition & Inpatient Treatment Handling:**
   - *Root Cause:* `acute.renal.failure` could be matched into generic renal/comorbidity domains rather than flagged as an acute condition that can develop later during hospitalization; `LVEF`, echocardiography, `oxygen.inhalation`, and `respiratory.support` needed uniform placement in a held sensitivity specification (`FS-C`), strictly barred from primary modeling.
4. **Absence of Explicit Feature-Set Approval Enforcement:**
   - *Root Cause:* Candidate feature-set JSONs did not carry `ready_for_actual_modeling: false` / `scientific_approval_status: "PENDING_RESEARCHER_APPROVAL"`, and `leakage_firewall.py` lacked a dedicated gate rejecting unapproved feature sets or conditional features.
5. **Phase 02 vs Phase 03 In-Hospital Mortality & Disposition Discrepancy:**
   - *Root Cause:* Phase 02 measured in-hospital mortality from `outcome.during.hospitalization`, whereas initial Phase 03 pooled `outcome.during.hospitalization` and `DestinationDischarge` silently and collapsed `Unknown` / non-routine `DestinationDischarge` strings into `facility_transfer_or_alternative`.
6. **Overstated Competing-Risk Survival Feasibility:**
   - *Root Cause:* `competing_outcomes.py` previously evaluated survival feasibility using only presence of death/readmission time columns and unknown ordering count, ignoring unresolved endpoint time origin, follow-up completeness (`follow.up.status`), absence of last-known censoring dates, administrative censoring, and missing event times among positive cases.
7. **Phase 02 Preliminary Discharge-Time Diagnostic Leakage in Logs:**
   - *Root Cause:* Pipeline orchestration invoked Phase 02's `audit_preliminary_leakage` with the shared logger, printing `"relative to discharge prediction time"` inside Step 03 execution logs without clarifying its preliminary diagnostic-only role.

---

## 2. Summary of Implemented Corrections

1. **Publication-Based Timing Evidence Registry ([`publication_evidence.py`](file:///F:/EngBoushra/PHD/ML/research-v3/heart-failure-research/src/cohort_definition/publication_evidence.py)):** Mapped Zigong v1.3 clinical variables to Zhang et al. (2021) Sections/DOIs across 8 explicit timing windows (`PRE_ADMISSION_HISTORY`, `ADMISSION_BASELINE`, `ADMISSION_DAY_MEASUREMENT`, `DAY_ONE_LABORATORY`, `IN_HOSPITAL_UNSPECIFIED`, `AT_DISCHARGE`, `POST_DISCHARGE`, `UNRESOLVED_TIMING`) and exported `FEATURE_TIMING_EVIDENCE_REGISTER.csv`.
2. **Revised Prediction Setting ([`endpoint_specification.py`](file:///F:/EngBoushra/PHD/ML/research-v3/heart-failure-research/src/cohort_definition/endpoint_specification.py)):** Adopted **Admission-Day Baseline Assessment Prediction (Retrospective Baseline Prognostic Modeling)**, explicitly separating Prediction Time, Assessment Window, Follow-Up Origin, and 28-Day Horizon, auditing Day 0/Day 1 event overlap, and explicitly disclaiming real-time clinical deployment readiness.
3. **Restructured Feature Sets ([`feature_sets.py`](file:///F:/EngBoushra/PHD/ML/research-v3/heart-failure-research/src/cohort_definition/feature_sets.py)):**
   - `FS-A` (`FS_A_minimal_admission_baseline.json`): Minimal baseline comparison (`PRE_ADMISSION_HISTORY` + `ADMISSION_BASELINE`).
   - `FS-B` (`FS_B_admission_day_clinical.json`): Proposed main candidate feature set (`FS-A` + publication-supported `ADMISSION_DAY_MEASUREMENT` + `DAY_ONE_LABORATORY`).
   - `FS-C` (`FS_C_extended_conditional_clinical.json`): Conditional sensitivity candidates (`acute.renal.failure`, `type.II.respiratory.failure`, `LVEF`, echo, `respiratory.support`, `oxygen.inhalation`, and unverified dictionary items), barred from primary modeling.
   - `FS-M` (`FS_M_medication_deferred.json`): Separately deferred `dat_md.csv` medication specification.
4. **Hardened Leakage Firewall ([`leakage_firewall.py`](file:///F:/EngBoushra/PHD/ML/research-v3/heart-failure-research/src/cohort_definition/leakage_firewall.py)):** Added `enforce_approved_modeling_feature_set(...)` rejecting any feature set with `ready_for_actual_modeling != true` or `scientific_approval_status != "APPROVED"`, and rejecting `ELIGIBLE_CONDITIONAL` features unless explicitly authorized.
5. **Reconciled Dispositions ([`disposition_reconciliation.py`](file:///F:/EngBoushra/PHD/ML/research-v3/heart-failure-research/src/cohort_definition/disposition_reconciliation.py)):** Independently cross-tabulates `outcome.during.hospitalization` $\times$ `DestinationDischarge`, quantifies concordant vs discordant deaths (`EX-08A` vs `EX-08B`), separates `HealthcareFacility` transfers (`EX-10A`) from `Unknown`/`Other` (`EX-10B`), and leaves Cohort A untouched as primary.
6. **7-Criterion Competing-Risk Feasibility Audit ([`competing_outcomes.py`](file:///F:/EngBoushra/PHD/ML/research-v3/heart-failure-research/src/cohort_definition/competing_outcomes.py)):** Evaluates origin verification, ordering, follow-up completeness, last-known follow-up censoring column presence, administrative censoring, event-positive missing times, and absence ambiguity; defaults to `NOT_ESTABLISHED_INSUFFICIENT_CENSORING_AND_FOLLOW_UP_EVIDENCE` whenever survival conditions fail.
7. **Clean Prediction-Time Logging ([`pipeline.py`](file:///F:/EngBoushra/PHD/ML/research-v3/heart-failure-research/src/cohort_definition/pipeline.py)):** Isolates Phase 02 preliminary discharge diagnostic logging and states Step 03's Admission-Day Baseline Assessment Prediction setting unambiguously.
