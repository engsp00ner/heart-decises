# Publication-Based Clinical Feature Timing Evidence

**Project:** Heart Failure Readmission Prediction  
**Primary Literature Sources:**
- Zhang, Z., Cao, L., Chen, R., Zhao, Y., Lv, L., Xu, Z., & Xu, P. *Electronic healthcare records and external outcome data for hospitalized patients with heart failure*. *Scientific Data* 8, 46 (2021). DOI: `https://doi.org/10.1038/s41597-021-00835-9` (`https://www.nature.com/articles/s41597-021-00835-9`, PMCID: `PMC7865067`).
- PhysioNet Repository: `https://physionet.org/content/heart-failure-zigong/1.3/` (v1.3).

---

## 1. Eight Documented Measurement-Timing Windows

| Timing Window | Publication / Dictionary Basis | Interpretation & Modeling Role |
| :--- | :--- | :--- |
| `PRE_ADMISSION_HISTORY` | *Methods — Data Extraction (Front Sheet & Admission Notes)*: Demographics (`age`, `ageCat`, `gender`, `occupation`) and chronic Charlson/medical comorbidities documented at admission. | Available at admission presentation; included in `FS-A` and `FS-B`. |
| `ADMISSION_BASELINE` | *Methods — Data Extraction (Front Sheet)*: Initial triage logistics (`admission.way`, `admission.ward`). | Available at admission; included in `FS-A` and `FS-B`. |
| `ADMISSION_DAY_MEASUREMENT` | *Methods & Data Records — Baseline Clinical Characteristics*: Anthropometrics (`height`, `weight`, `BMI`), vitals (`body.temperature`, `pulse`, `respiration`, `systolic.blood.pressure`, `diastolic.blood.pressure`, `map`), HF class (`type.of.heart.failure`, `NYHA`, `Killip`), and GCS (`consciousness`, `eye.opening`, `verbal.response`, `movement`) measured on the **day of admission**. | Calendar admission-day measurement (does NOT guarantee instantaneous hour-zero triage); included in `FS-B` main candidate set. |
| `DAY_ONE_LABORATORY` | *Methods & Data Records — Laboratory Findings*: Hematology/CBC, coagulation, renal function, electrolytes, liver panel, cardiac biomarkers (`BNP`, `high.sensitivity.troponin`, `CK-MB`), inflammatory markers (`hs-CRP`), lipids, thyroid/glucose, and blood gases obtained on **day one** of hospital admission. | Calendar Day 1 laboratory panel (does NOT guarantee hour-zero or rolling 24h timestamp); included in `FS-B` main candidate set. |
| `IN_HOSPITAL_UNSPECIFIED` | *Methods & Data Records — Echocardiography, Acute Complications, Inpatient Support*: `LVEF`, `LVEDD`, mitral/tricuspid Doppler parameters, `acute.renal.failure`, `type.II.respiratory.failure`, `oxygen.inhalation`, `respiratory.support`. | Lacks guaranteed baseline/Day 1 onset prior to events or treatment decisions; held as `HOLD_TIMING_VERIFICATION` (`FS-C` conditional sensitivity only). |
| `AT_DISCHARGE` | Discharge destination (`DestinationDischarge`), `discharge.department`, `dischargeDay`. | Post-admission discharge information; strictly `EXCLUDED_*`. |
| `POST_DISCHARGE` | External follow-up outcomes (`re.admission.within.*`, `death.within.*`, `return.to.emergency.department.*`, `follow.up.status`) and time-to-event columns. | Strictly `EXCLUDED_OUTCOME` / `EXCLUDED_TEMPORAL_LEAKAGE`. |
| `UNRESOLVED_TIMING` | `visit.times` (unverified historical vs cumulative count), undocumented variables, or unlisted dictionary columns without explicit timing. | Strictly barred from primary `FS-A` and `FS-B`. |

## 2. Evidence Matching Governance Rules
1. **Variable-Level Matching Only:** No variable is promoted solely from category membership or column name plausibility.
2. **Dictionary Override Precedence:** Explicit `AT_DISCHARGE` or `POST_DISCHARGE` dictionary statements always override publication or name heuristics.
3. **Acute vs Chronic Distinction:** Chronic admission-note Charlson comorbidities belong to `PRE_ADMISSION_HISTORY`, whereas `acute.renal.failure` and `type.II.respiratory.failure` are placed in `IN_HOSPITAL_UNSPECIFIED` (`HOLD_TIMING_VERIFICATION`) because acute complications can arise later during hospitalization.
4. **Machine-Readable Register:** See [`FEATURE_TIMING_EVIDENCE_REGISTER.csv`](file:///F:/EngBoushra/PHD/ML/research-v3/heart-failure-research/docs/phase_03/FEATURE_TIMING_EVIDENCE_REGISTER.csv) for the complete 11-column reference mapping.
