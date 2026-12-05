# Competing Outcome Strategy — Step 03 (Post-Corrective Audit)

**Project:** Heart Failure Readmission Prediction  
**Target Endpoint:** `re.admission.within.28.days`

---

## 1. Reconciled Disposition & Event-Ordering Audit
Using `outcome.during.hospitalization`, `DestinationDischarge` (reconciled via `disposition_reconciliation.py` without overwriting raw columns), `death.within.28.days`, `death.within.3.months`, `death.within.6.months`, `time.of.death..days.from.admission.`, and `re.admission.time..days.from.admission.`, Stage E tracks six mortality event-ordering pathways and all reconciled disposition groups (`CONFIRMED_IN_HOSPITAL_DEATH_CONCORDANT`, `DISCORDANT_DEATH_OUTCOME_ONLY`, `DISCORDANT_DEATH_DESTINATION_ONLY`, `DISCHARGE_AGAINST_MEDICAL_ADVICE`, `ALIVE_HEALTHCARE_FACILITY_TRANSFER`, `ALIVE_UNKNOWN_DESTINATION`, `ALIVE_OTHER_NON_ROUTINE_DESTINATION`, `UNKNOWN_OR_UNMAPPED_OUTCOME`, `CONFIRMED_ROUTINE_HOME_DISCHARGE`).

## 2. Seven-Criterion Survival Feasibility Policy
Formal Fine-Gray or cause-specific hazard modeling is **never** declared feasible solely because `time.of.death` and `re.admission.time` columns exist. All 7 criteria in [`COMPETING_RISK_FEASIBILITY_REVIEW.md`](file:///F:/EngBoushra/PHD/ML/research-v3/heart-failure-research/docs/phase_03/COMPETING_RISK_FEASIBILITY_REVIEW.md) must pass; otherwise `feasibility_verdict` is `NOT_ESTABLISHED_INSUFFICIENT_CENSORING_AND_FOLLOW_UP_EVIDENCE` and the study retains the observed-event binary readmission objective in Cohort A alongside Cohort B discharge-alive sensitivity analyses.
