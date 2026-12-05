# Prediction Setting Adjudication — Step 03

**Project:** Heart Failure Readmission Prediction  
**Adopted Primary Prediction Setting:** **Admission-Day Baseline Assessment Prediction** *(Retrospective Baseline Prognostic Modeling)*

---

## 1. Four Separated Methodological Concepts

1. **Prediction Time:** Completion of the index admission-day baseline clinical evaluation and day-one laboratory assessment (`FS-B` main candidate; `FS-A` provides a minimal front-sheet/history baseline comparison).
2. **Assessment Window:** Calendar Day 1 / day of index hospital admission (baseline vitals, NYHA/Killip/GCS, admission-note history, and day-one blood panels). **Explicit limitation:** Calendar Day 1 documentation does *not* prove instantaneous hour-zero triage availability or exact rolling 24-hour specimen timestamps.
3. **Outcome Follow-Up Origin:** Evaluated empirically across admission-origin (`0 <= T_adm <= 28`), discharge-origin (`0 <= T_adm - dischargeDay <= 28`), and unresolved/mixed semantics. Original binary `re.admission.within.28.days` is preserved unmodified as `"dataset-defined 28-day readmission outcome"`.
4. **Outcome Observation Horizon:** **28 days** (`re.admission.within.28.days`, strictly distinct from 30-day readmission).

## 2. Intra-Day Landmark & Early-Event Window Assessment

- Zigong v1.3 releases integer-day length of stay (`dischargeDay`) and event timing (`days.from.admission`) without sub-day hour/minute specimen or event timestamps.
- `audit_early_events_during_assessment_window(...)` quantifies records in each local execution exhibiting `dischargeDay == 0`, `dischargeDay <= 1`, `time.of.death <= 1`, or `re.admission.time <= 1`.
- Because intra-day specimen order relative to Day 0/Day 1 discharges or events cannot be established from sub-day timestamps (`precise_intraday_landmark_verifiable == False`), this study is explicitly framed as **retrospective baseline prognostic modeling**, **NOT** validated real-time point-of-care deployment.
