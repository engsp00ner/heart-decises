# Endpoint Specification — Step 03 (Post-Corrective Audit)

**Project:** Heart Failure Readmission Prediction  
**Target Column:** `re.admission.within.28.days`  
**Operational Label:** **Dataset-defined 28-day readmission outcome** *(never renamed to 30-day readmission; never modified)*  
**Prediction Paradigm:** **Admission-Day Baseline Assessment Prediction (Retrospective Baseline Prognostic Modeling)**

---

## 1. Four Separated Temporal Concepts

| Concept | Step 03 Operational Specification | Methodological Rule |
| :--- | :--- | :--- |
| **1. Prediction Time** | End of admission-day baseline clinical & day-one laboratory assessment (`FS-B` main candidate; `FS-A` minimal baseline comparison). | Explicitly retrospective baseline prognostic modeling; validated real-time hour-zero triage deployment is **not** claimed. |
| **2. Assessment Window** | Calendar day of admission (baseline vitals/scores/HF class) + Day 1 laboratory findings + admission-note history. | Calendar Day 1 does **not** guarantee instantaneous hour-zero availability or rolling 24h specimen timestamps; early Day 0/1 discharge/death/readmission counts are audited locally. |
| **3. Outcome Follow-Up Origin** | Evaluated empirically via `re.admission.time..days.from.admission.` and `dischargeDay` across admission-origin (`0 <= T_adm <= 28`), discharge-origin (`0 <= T_adm - LOS <= 28`), and mixed/unresolved hypotheses. | Binary endpoint does **not** inherit `T_origin` of another timing column; raw labels preserved unchanged. |
| **4. Observation Horizon** | **28 days** (`re.admission.within.28.days`). | Preserved strictly at 28 days. 3-month and 6-month endpoints remain outside primary modeling. |

## 2. Formal Specification Fields

- **Target Variable:** `re.admission.within.28.days` (`1`/`1.0` = Positive, `0`/`0.0` = Negative; missing/invalid excluded via `EX-06`/`EX-07` and never mapped to `0`).
- **Outcome Specificity:** HF-specific vs all-cause and planned vs unplanned readmission status are unverified in dataset documentation.
- **Competing Events:** Cohort A retains confirmed/reconciled in-hospital deaths and post-discharge deaths with valid binary target (`0`) under an observed-event estimand under competing mortality conditions.
- **Evidence Sources:** Zhang et al., *Scientific Data* 8, 46 (2021) (`10.1038/s41597-021-00835-9`), PhysioNet `heart-failure-zigong/1.3`, local data dictionary, and local temporal-origin / Day 0–1 event diagnostics.
