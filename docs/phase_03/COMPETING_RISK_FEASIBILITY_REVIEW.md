# Competing-Risk Survival Feasibility Review — Step 03

**Project:** Heart Failure Readmission Prediction

---

## 1. Why Presence of Event-Time Columns Is Insufficient
Having `time.of.death..days.from.admission.` and `re.admission.time..days.from.admission.` columns does **not** establish feasibility for Fine-Gray subdistribution hazard or cause-specific hazard modeling. Formal competing-risk survival modeling requires all seven verifiable conditions:

1. **Endpoint Time Origin Verified:** Whether the 28-day window begins at admission or discharge must be unambiguously documented.
2. **Event Ordering Verified:** Dual readmission + mortality cases within 28 days must have unambiguous event timestamps with zero temporal contradictions (`t_death < t_readm`).
3. **Follow-Up Completeness Verified:** No unrecorded loss to follow-up (`follow.up.status` lost/missing).
4. **Last-Known Follow-Up Censoring Time Present:** An explicit censoring / last-contact time column for survivors without readmission.
5. **Administrative Censoring Verified:** Confirmation that censoring is non-informative and bounded cleanly at Day 28 (or discharge + 28d).
6. **Event-Positive Timing Completeness:** Zero event-positive rows (`r28 == 1`, `d28 == 1`, in-hospital deaths) missing their corresponding event times.
7. **Absence-of-Time Ambiguity Resolved:** An empty `re.admission.time..days.from.admission.` cell cannot prove true absence of readmission over complete 28-day follow-up unless follow-up completeness and censoring times are independently verified.

## 2. Step 03 Verdict & Modeling Objective
- **Verdict:** Whenever any of the 7 conditions fails (e.g., missing last-known follow-up censoring time or unresolved origin), `competing_outcomes.py` emits `NOT_ESTABLISHED_INSUFFICIENT_CENSORING_AND_FOLLOW_UP_EVIDENCE` (`formal_fine_gray_or_csh_feasible_without_censoring_assumptions == False`).
- **Retained Objective:** Retain the primary binary dataset-defined 28-day readmission endpoint under an explicit **observed-event estimand** in Cohort A, accompanied by Cohort B sensitivity analysis and optional composite mortality-or-readmission sensitivity analysis in later modeling phases.
