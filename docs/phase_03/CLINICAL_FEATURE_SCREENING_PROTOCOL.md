# Clinical Feature Screening Protocol — Step 03 (Post-Corrective Audit)

**Project:** Heart Failure Readmission Prediction  
**Scope:** Variable-level publication evidence screening across `dat.csv` and relationship screening of `dat_md.csv`

---

## 1. Variable-Level Evidence & 8 Timing Windows
Every column of `dat.csv` is audited across the 23 clinical categories and mapped via exact variable-level lookup against Zhang et al. (*Scientific Data* 2021) / PhysioNet `heart-failure-zigong/1.3` (`publication_evidence.py`) and local `dataDictionary.csv` across 8 timing windows:
`PRE_ADMISSION_HISTORY`, `ADMISSION_BASELINE`, `ADMISSION_DAY_MEASUREMENT`, `DAY_ONE_LABORATORY`, `IN_HOSPITAL_UNSPECIFIED`, `AT_DISCHARGE`, `POST_DISCHARGE`, `UNRESOLVED_TIMING`.

- Explicit `AT_DISCHARGE` or `POST_DISCHARGE` dictionary statements override all lower-level evidence (`EXCLUDED_TEMPORAL_LEAKAGE`).
- Variables absent from both the variable-level publication registry and explicit dictionary timing are never automatically promoted (`ELIGIBLE_CONDITIONAL` / `HOLD_*`, excluded from primary `FS-A` and `FS-B`).

## 2. Candidate Feature-Set Structure (All Pending Researcher Approval)

| Feature Set | File Artifact | Role | Eligible Scope |
| :--- | :--- | :--- | :--- |
| **`FS-A`** | `FS_A_minimal_admission_baseline.json` | Limited baseline comparison | `PRE_ADMISSION_HISTORY` + `ADMISSION_BASELINE` (`age`, `ageCat`, `gender`, `occupation`, `admission.way`, `admission.ward`, chronic admission-note Charlson comorbidities) |
| **`FS-B`** | `FS_B_admission_day_clinical.json` | **Proposed main candidate feature set** | `FS-A` + variable-level publication-supported `ADMISSION_DAY_MEASUREMENT` (vitals, BMI/height/weight, NYHA, Killip, HF type, GCS) + `DAY_ONE_LABORATORY` panels |
| **`FS-C`** | `FS_C_extended_conditional_clinical.json` | Conditional clinical sensitivity only | Held `IN_HOSPITAL_UNSPECIFIED` variables (`LVEF`, echo parameters, `acute.renal.failure`, `type.II.respiratory.failure`, `respiratory.support`, `oxygen.inhalation`) + conditional non-registry items; `allowlist_columns: []` until verified |
| **`FS-M`** | `FS_M_medication_deferred.json` | Separately deferred medication specification | `dat_md.csv` (`1:N` cardinality without pre-$T_0$ timestamps; deferred outside primary pipeline) |

**Mandatory Gate:** All 4 JSON artifacts carry `ready_for_actual_modeling: false` and `scientific_approval_status: "PENDING_*"`. Step 04 must reject any unapproved artifact via `enforce_approved_modeling_feature_set`.
