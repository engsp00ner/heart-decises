# In-Hospital Mortality & Disposition Reconciliation Protocol

**Project:** Heart Failure Readmission Prediction  
**Reconciled Source Fields:** `outcome.during.hospitalization` $\times$ `DestinationDischarge`

---

## 1. Root Cause of Phase 02 vs Phase 03 Discrepancy
- **Phase 02 (`outcomes.py`):** Identified in-hospital mortality strictly from `outcome.during.hospitalization` (`Dead`), separating `Alive`, `Dead`, `DischargeAgainstOrder`, and unmapped strings.
- **Initial Phase 03 (`cohort_rules.py`):** Combined `outcome.during.hospitalization` and `DestinationDischarge` into a single union indicator and routed `Unknown` or non-home `DestinationDischarge` values into `transfer_or_alternative`.

## 2. Auditable Adjudication Rules (Raw Columns Preserved Unaltered)

| Reconciled State | `outcome.during.hospitalization` | `DestinationDischarge` | Sensitivity Exclusion Rule |
| :--- | :--- | :--- | :--- |
| `CONFIRMED_IN_HOSPITAL_DEATH_CONCORDANT` | `Dead` | `Died` | `EX-08A` (Cohort B & C) |
| `DISCORDANT_DEATH_OUTCOME_ONLY` | `Dead` | Not `Died` (`Home`/`Unknown`/blank) | `EX-08A` (Cohort B & C) |
| `DISCORDANT_DEATH_DESTINATION_ONLY` | Not `Dead` (`Alive`/`DAMA`/unmapped) | `Died` | `EX-08B` (Cohort B & C; flagged separately) |
| `DISCHARGE_AGAINST_MEDICAL_ADVICE` | `DischargeAgainstOrder` | Not `Died` | `EX-09` (Cohort C only) |
| `ALIVE_HEALTHCARE_FACILITY_TRANSFER` | `Alive` | `HealthcareFacility` / explicit transfer | `EX-10A` (Cohort C only) |
| `ALIVE_UNKNOWN_DESTINATION` | `Alive` | `Unknown` / blank | `EX-10B` (Cohort C only; NOT called transfer) |
| `ALIVE_OTHER_NON_ROUTINE_DESTINATION` | `Alive` | Other non-home, non-transfer string | `EX-10B` (Cohort C only) |
| `UNKNOWN_OR_UNMAPPED_OUTCOME` | Unmapped / blank | Not `Died` | `EX-10B` (Cohort C only) |
| `CONFIRMED_ROUTINE_HOME_DISCHARGE` | `Alive` | `Home` | Retained in Cohort A, B, and C |

## 3. Non-Overwriting Guarantee
Original `outcome.during.hospitalization` and `DestinationDischarge` columns are never overwritten. Discordant records (`EX-08B`) and non-transfer `Unknown`/`Other` records (`EX-10B`) are explicitly tabulated in `disposition_crosstab.csv` and `disposition_reconciliation_report.md`. Cohort A remains the proposed primary cohort retaining all valid-target dispositions.
