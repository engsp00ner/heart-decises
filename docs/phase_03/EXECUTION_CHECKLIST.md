# Step 03 Execution Checklist (Post-Corrective Audit)

- [x] Build variable-level publication timing evidence registry (`publication_evidence.py`) with 8 timing windows and export `docs/phase_03/FEATURE_TIMING_EVIDENCE_REGISTER.csv` (187 Zigong v1.3 variable mappings).
- [x] Revise primary prediction setting to **Admission-Day Baseline Assessment Prediction** with 4-concept separation and Day 0/1 early-event overlap audit (`endpoint_specification.py`).
- [x] Revise candidate feature sets (`FS-A` minimal baseline, `FS-B` publication-supported main candidate, `FS-C` conditional clinical sensitivity, `FS-M` deferred medication specification), all carrying `ready_for_actual_modeling: false`.
- [x] Harden leakage firewall (`enforce_approved_modeling_feature_set`) to reject unapproved feature sets and unapproved conditional columns.
- [x] Implement `disposition_reconciliation.py` reconciling `outcome.during.hospitalization` $\times$ `DestinationDischarge` (`EX-08A`/`08B`, `EX-09`, `EX-10A`/`10B`).
- [x] Implement 7-criterion competing-risk survival feasibility audit (`competing_outcomes.py`).
- [x] Suppress Phase 02 discharge-time log phrasing in Step 03 pipeline (`pipeline.py`) and capture traceability cleanly.
- [x] Create corrective audit documentation (`STEP_03_CORRECTIVE_AUDIT.md`, `PUBLICATION_FEATURE_TIMING_EVIDENCE.md`, `PREDICTION_SETTING_ADJUDICATION.md`, `DISPOSITION_RECONCILIATION_PROTOCOL.md`, `COMPETING_RISK_FEASIBILITY_REVIEW.md`).
- [x] Execute synthetic fixtures, synthetic pipeline, artifact verifier, and complete Phase 02 + Phase 03 regression pytest suite.
- [ ] **HUMAN GATE:** Re-run offline protected execution on actual Zigong v1.3 data (`run_phase_03.py --config configs\phase_03.yaml --data-dir "<PROTECTED_DATA_DIR>" --output-dir "<PROTECTED_OUTPUT_DIR>"`), review local reports, and sign off `RD-01`..`RD-06` and `feature_eligibility_register.csv` before Step 04.
