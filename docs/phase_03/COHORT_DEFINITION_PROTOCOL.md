# Cohort Definition Protocol — Step 03 (Post-Corrective Audit)

**Project:** Heart Failure Readmission Prediction  
**Primary Source Table:** `dat.csv` (Zigong Heart Failure Dataset v1.3)  
**Identifier Key:** `inpatient.number` *(retained solely for grouping, traceability, and integrity verification; barred from predictors)*  
**Primary Endpoint:** `re.admission.within.28.days` *(dataset-defined 28-day readmission outcome; strictly preserved unaltered)*

---

## 1. Candidate Cohort Definitions

### Cohort A — Admission-Day Baseline Primary Candidate *(Recommended Primary)*
- **Population:** All hospitalized HF admissions in `dat.csv` meeting `EX-01`..`EX-05` with valid `inpatient.number` and valid binary `re.admission.within.28.days` (`0` or `1`, via `EX-06`..`EX-07`).
- **Post-Admission Events:** Confirmed in-hospital deaths, discordant mortality records, DAMA, facility transfers, and unknown destinations with valid target encodings are **retained** to avoid post-admission selection bias.
- **Explicit Estimand:** Probability of the observed dataset-defined 28-day readmission event conditional on admission-day baseline covariates under the dataset's observed competing mortality conditions.

### Cohort B — Discharge-Alive Sensitivity Cohort
- **Population:** Subset of Cohort A excluding inpatient deaths via `EX-08A` (`outcome.during.hospitalization == Dead`) and `EX-08B` (`DestinationDischarge == Died` only, discordant cases separated for auditing).
- **Scientific Interpretation:** Survival-conditioned sensitivity population; not presented as standard 28-day post-discharge prediction unless origin is verified.

### Cohort C — Routine-Home-Discharge Sensitivity Cohort
- **Population:** Subset of Cohort B excluding `EX-09` (DAMA), `EX-10A` (documented `HealthcareFacility` transfers), and `EX-10B` (`Unknown` / other non-routine destinations, kept strictly distinct from transfers).

## 2. Deterministic Inclusion & Exclusion Rules (Sequential, Zero Double-Counting)

| Order | Rule ID | Condition Excluded | Pred-Time Info Only? | Applies To |
| :---: | :--- | :--- | :---: | :--- |
| 1 | `EX-01` | Empty record across all non-index columns | Yes | Cohort A, B, C |
| 2 | `EX-02` | Missing, blank, or provisional missing `inpatient.number` | Yes | Cohort A, B, C |
| 3 | `EX-03` | Exact duplicate rows across non-index columns (retain first) | Yes | Cohort A, B, C |
| 4 | `EX-04` | Conflicting duplicate `inpatient.number` keys | Yes | Cohort A, B, C |
| 5 | `EX-05` | Explicitly flagged incompatible source population (`source.population.flag`, if present) | Yes | Cohort A, B, C |
| 6 | `EX-06` | Missing or provisional missing primary target `re.admission.within.28.days` | No | Cohort A, B, C |
| 7 | `EX-07` | Unsupported non-binary encoding in `re.admission.within.28.days` | No | Cohort A, B, C |
| 8 | `EX-08A` | In-hospital mortality reported in `outcome.during.hospitalization` (Phase 02 mortality source) | No | Cohort B, C only |
| 9 | `EX-08B` | Discordant mortality reported in `DestinationDischarge` only (`outcome != Dead`) | No | Cohort B, C only |
| 10 | `EX-09` | Discharge against medical advice (`DischargeAgainstOrder` / DAMA) | No | Cohort C only |
| 11 | `EX-10A` | Documented alive `HealthcareFacility` / explicit facility transfer | No | Cohort C only |
| 12 | `EX-10B` | Alive `Unknown` / blank / other non-routine destination (strictly distinct from transfers) | No | Cohort C only |

**Prohibited Exclusions:** General laboratory missingness, extreme biomarker values, or auxiliary variable missingness must **never** trigger patient exclusions.
