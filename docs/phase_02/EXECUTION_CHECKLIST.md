# Phase 02 Execution Checklist

Standardized Status Legend:
- `IMPLEMENTED`
- `SYNTHETIC TESTS PASSED`
- `LOCAL EXECUTION REQUIRED`
- `ACTUAL DATA VALIDATION COMPLETED`
- `MANUAL VERIFICATION REQUIRED`
- `BLOCKED`

| ID | Stage / Task | Deliverable / Target | Verified Status | Evidence / Notes |
| :--- | :--- | :--- | :--- | :--- |
| A.1 | Inspect permissible workspace structure | Top-level scan (restricted data untouched) | IMPLEMENTED | Restricted folder/zip never read or opened |
| A.2 | Review official PhysioNet DUA & publication docs | `DATA_GOVERNANCE.md`, web docs | IMPLEMENTED | PhysioNet DUA + DOI `10.1038/s41597-021-00835-9` reviewed |
| A.3 | Access Notion Master Research Plan (`41dedc6d...`) | Notion MCP read check | BLOCKED | Notion API returned `404 object_not_found` (page not shared with integration) |
| A.4 | Create planning, checklist, risk register, validation protocol | `docs/phase_02/*.md` | IMPLEMENTED | Stage A docs + corrective audit update saved locally |
| B.1 | Create isolated Python 3.11 `.venv` & pin dependencies | `.venv`, `requirements.txt`, `pyproject.toml` | IMPLEMENTED | CPython 3.11.15; 7 direct packages pinned (`pandas==3.1.1`, etc.); zero ML/DL packages |
| B.2 | Configure VCS & AI ignore safeguards | `.gitignore`, `.aiignore` | IMPLEMENTED | Excludes raw data, `reports/phase_02/local/*`, `results/phase_02/tables|figures/*`, `.venv`, logs |
| C.1 | Implement & test Stage C inventory & pre-pandas header audit | `inventory.py`, `test_inventory.py` | SYNTHETIC TESTS PASSED | Verified CSV/TSV/XLSX/TXT loading, duplicate/blank headers, empty/corrupt files, dimension check |
| D.1 | Implement & test Stage D schema, dictionary & embedded unit/timing audit | `dictionary_schema.py`, `test_dictionary_schema.py`, `test_corrective_audit_regressions.py` | SYNTHETIC TESTS PASSED | Verified dictionary-first ID & category parsing, embedded units/timing, 8 separated audit fields |
| E.1 | Implement & test Stage E identity & relational integrity | `identity_integrity.py`, `test_identity_integrity.py`, `test_corrective_audit_regressions.py` | SYNTHETIC TESTS PASSED | Verified dictionary patient ID override (`"The patient unique ID"`), uniqueness vs assumption distinction |
| F.1 | Implement & test Stage F outcome, temporal origin & multicategorical checks | `outcomes.py`, `test_outcomes.py`, `test_corrective_audit_regressions.py` | SYNTHETIC TESTS PASSED | Verified 28d temporal origin diagnostics, 4-group in-hospital parsing, cross-horizon 2x2 diagnostics |
| G.1 | Implement & test Stage G descriptive missingness audit | `missingness.py`, `test_missingness.py` | SYNTHETIC TESTS PASSED | Verified 6 tier boundaries, provisional tokens, 100%-missing column, co-missing clusters |
| H.1 | Implement & test Stage H nuanced data quality & plausibility audit | `quality.py`, `test_quality.py`, `test_corrective_audit_regressions.py` | SYNTHETIC TESTS PASSED | Verified `finding_interpretation`, non-error INFO clinical/skew/span flags, token-boundary alias matching |
| I.1 | Implement & test Stage I dictionary-first leakage audit | `leakage.py`, `test_leakage.py`, `test_corrective_audit_regressions.py` | SYNTHETIC TESTS PASSED | Verified all 6 preliminary leakage classes & synchronized 8 separated fields |
| J.1 | Implement & test Stage J Tables 1-8, 6 Figures, 10 Reports | `tables.py`, `figures.py`, `reporting.py`, `test_reporting_and_figures.py` | SYNTHETIC TESTS PASSED | All 10 synthetic reports, 8 CSV tables, 6 PNG (300 DPI) + 6 SVG figures generated & inspected |
| K.1 | Generate deterministic synthetic & edge-case fixtures | `scripts/create_synthetic_fixtures.py` | SYNTHETIC TESTS PASSED | Deterministic fixtures (`seed=42`) updated with all corrective audit edge cases |
| K.2 | Execute complete automated pytest suite (incl. 6 regression tests) | `tests/test_*.py` | SYNTHETIC TESTS PASSED | `23 passed in 14.63s`, 0 failed, 0 skipped |
| K.3 | Verify determinism, input immutability, privacy & offline AST | `test_reproducibility_and_governance.py`, CLI synthetic run | SYNTHETIC TESTS PASSED | Byte-identical JSON/CSVs, `inputs_unmodified == True`, canary tokens shielded, zero net/ML imports |
| L.1 | Isolate raw Zigong dataset outside AI-indexed workspace | External protected path | MANUAL VERIFICATION REQUIRED | Ensure raw files sit outside AI-accessible workspaces prior to offline re-execution |
| L.2 | Re-run offline corrective audit on actual Zigong v1.3 dataset | `reports/phase_02/local/*`, `results/phase_02/*` | LOCAL EXECUTION REQUIRED | Must be re-executed offline by human researcher after corrective code updates |
| L.3 | Conduct human scientific & DUA governance review of updated local outputs | Step 02 -> Step 03 Gate | MANUAL VERIFICATION REQUIRED | Required before releasing aggregate findings or beginning Step 03 |
| M.1 | Produce corrective audit report, final review & Step 03 handoff | `STEP_02_CORRECTIVE_AUDIT.md`, `reports/phase_02/review/*.md` | IMPLEMENTED | Software verdict (`GO`) separated from Dataset verdict (`REVISE / PENDING LOCAL RE-EXECUTION`) |
