# Data Leakage Policy & Hardened Firewall — Step 03 (Post-Corrective Audit)

**Project:** Heart Failure Readmission Prediction

---

## 1. Strictly Excluded Columns
1. **Patient & Quasi-Identifiers:** `inpatient.number`, `admission.date`
2. **Structural & Screening Indices:** Blank/`Unnamed:*`/`__blank_col*`, `source.population.flag`
3. **All Clinical Outcomes:** `re.admission.within.28.days`, `re.admission.within.3.months`, `re.admission.within.6.months`, `death.within.28.days`, `death.within.3.months`, `death.within.6.months`, `outcome.during.hospitalization`, `return.to.emergency.department.within.6.months`
4. **Follow-Up & Event Timings:** `time.of.death..days.from.admission.`, `re.admission.time..days.from.admission.`, `time.to.emergency.department.within.6.months`, `follow.up.status`
5. **Discharge Information & Outcome Proxies:** `DestinationDischarge`, `discharge.department`, `dischargeDay`
6. **Unresolved Administrative Timing:** `visit.times` (barred from `FS-A`, `FS-B`, AND `FS-C` unless historical pre-index truncation is independently verified)
7. **Held Inpatient / Acute / Conditional Candidates:** `acute.renal.failure`, `type.II.respiratory.failure`, `LVEF`, echocardiography variables, `respiratory.support`, `oxygen.inhalation`, undocumented fields, duplicate copies, and unlisted `ELIGIBLE_CONDITIONAL` columns

## 2. Hard Allowlist & Approval Gate (`LeakageFirewallError`)
- `enforce_predictor_allowlist(...)` enforces hard prohibited pattern blocking, verified inventory membership, and eligible status validation.
- `enforce_approved_modeling_feature_set(...)` additionally requires `ready_for_actual_modeling is True` and `scientific_approval_status == "APPROVED"`, rejecting `ELIGIBLE_CONDITIONAL` features unless `allow_conditional_features=True` is explicitly authorized.
- Phase 02's preliminary discharge-time leakage check is logged strictly as a historical traceability diagnostic (`[DIAGNOSTIC]`) and has zero control over Step 03 eligibility.
