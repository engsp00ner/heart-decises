# Phase 02 Validation Protocol & Acceptance Criteria

## 1. Dual-Gate Acceptance Architecture

Phase 02 separates **Software Readiness** from **Actual Dataset Validation**. Passing synthetic tests NEVER constitutes validation of the clinical Zigong dataset.

### Gate 1 — Software Acceptance Criteria (Autonomous Verification Allowed)
1. Reproducible Python 3.11 virtual environment with pinned dependencies and zero unauthorized ML/DL libraries.
2. Deterministic end-to-end execution of Stages C–J (`python scripts/run_phase_02.py --config configs/phase_02_synthetic.yaml`).
3. 100% pass rate on automated synthetic & edge-case tests covering all 18 required test scenarios.
4. Proven raw input immutability (identical pre/post SHA-256 checksums).
5. Proven restricted-output safeguards (canary raw values never appear in console logs, sanitized errors, reports, tables, or figures; zero external API/network calls).
6. Complete offline human execution documentation (`README.md`, `configs/phase_02.yaml`).

### Gate 2 — Actual Dataset Acceptance Criteria (Human Offline Execution Required)
1. Offline execution completed on protected external Zigong v1.3 data directory using `configs/phase_02.yaml`.
2. Observed tables, dimensions, file SHA-256s, and discrepancies vs published paper (`2,008` patients / `166–168` variables) verified locally.
3. Observational unit and patient vs hospitalization identity status verified (including feasibility of patient-grouped splitting).
4. 28-day readmission definition, encoding, follow-up start point, specificity (all-cause vs HF-specific vs unplanned), missing/unknown outcome counts, and mortality overlap verified locally.
5. Descriptive missingness tiers, data quality warnings, and provisional discharge-time leakage candidates reviewed by human researcher.
6. Explicit resolution or documented handling strategy for all critical methodological blockers before Step 03 starts.

---

## 2. Standardized Analytical Definitions

### Missingness Descriptive Tiers (Stage G)
- **Complete:** `0.0%`
- **Low:** `> 0.0%` to `<= 5.0%`
- **Moderate:** `> 5.0%` to `<= 20.0%`
- **Substantial:** `> 20.0%` to `<= 40.0%`
- **High:** `> 40.0%` to `<= 70.0%`
- **Very high:** `> 70.0%`

*(Descriptive only; no automatic feature deletion, no imputation, no MCAR/MAR/MNAR claims, and no outcome-conditioned predictor testing.)*

### Confidence Interval Policy (Stage F)
- Compute Wilson 95% score intervals ONLY when a verified patient-level identifier exists AND each patient has a single record (`n_records == n_distinct_patients`).
- If repeated records per patient exist or patient-level clustering cannot be ruled out (e.g., hospitalization ID only), omit Wilson intervals and flag cluster-aware estimation requirements.

### Provisional Clinical Variable Categories (Stage D)
`Demographics`, `Vital signs`, `Laboratory tests`, `Cardiac function`, `Clinical assessments`, `Medical history`, `Comorbidities`, `Medication information`, `Hospitalization information`, `Discharge information`, `Outcome variables`, `Follow-up variables`, `Identifiers`, `Unknown or unresolved`.

### Preliminary Leakage Classifications (Stage I — Reference Time: Hospital Discharge)
`Likely identifier`, `Likely outcome`, `Likely post-prediction information`, `Timing verification required`, `No obvious leakage detected`, `Unresolved`.

---

## 3. Expected Output Inventory

### Local Restricted Reports (`reports/phase_02/local/` or `reports/phase_02/synthetic/`)
1. `dataset_inspection.json`
2. `dataset_validation_report.md`
3. `outcome_validation_report.md`
4. `data_dictionary_audit.csv`
5. `feature_inventory.csv`
6. `missingness_report.csv`
7. `identifier_audit.csv`
8. `leakage_candidates.csv`
9. `data_quality_issues.csv`
10. `execution_manifest.json`

### Descriptive Tables (`results/phase_02/tables/` or `results/phase_02/synthetic/tables/`)
1. `table_01_dataset_file_inventory.csv`
2. `table_02_dataset_dimensions_and_units.csv`
3. `table_03_variable_inventory_and_categories.csv`
4. `table_04_outcome_distributions.csv`
5. `table_05_missingness_by_variable.csv`
6. `table_06_identifier_and_duplicate_summaries.csv`
7. `table_07_data_quality_warnings.csv`
8. `table_08_preliminary_leakage_candidates.csv`

### Descriptive Figures (`results/phase_02/figures/` or `results/phase_02/synthetic/figures/` — PNG ≥300 DPI + SVG)
1. `fig_01_missingness_summary_bar.{png,svg}`
2. `fig_02_missingness_distribution.{png,svg}`
3. `fig_03_variable_type_distribution.{png,svg}`
4. `fig_04_outcome_prevalence.{png,svg}`
5. `fig_05_clinical_category_distribution.{png,svg}`
6. `fig_06_data_quality_issue_summary.{png,svg}`
