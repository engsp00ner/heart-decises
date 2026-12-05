# Phase 02 Implementation Plan — Dataset Inspection and Validation

**Project:** Heart Failure Readmission Prediction  
**Phase:** Step 02 — Dataset Inspection and Validation  
**Reference Dataset Documentation:** PhysioNet `heart-failure-zigong/1.3/` & Zhang et al., *Scientific Data* (2021), DOI: `10.1038/s41597-021-00835-9`  
**Master Research Plan Note:** Notion page `41dedc6d3788817b80e5ea77fa5852ba` returned `404 object_not_found` (not shared with Notion integration); no unverified assumptions were drawn from it.

---

## 1. Phase Scope and Boundaries

### In Scope (Stages A–J)
- **Stage A:** Planning documentation, checklist, governance rules, risk register, and validation protocol.
- **Stage B:** Isolated Python 3.11 virtual environment, pinned Phase 02 inspection/reporting dependencies, `.gitignore` and `.aiignore` safeguards.
- **Stage C:** Offline dataset inventory, SHA-256 verification, encoding/delimiter detection, pre-pandas duplicate/blank header detection, and comparison against published literature expectations without forcing matches.
- **Stage D:** Data dictionary parsing, variable schema profiling, 14 clinical categories with explicit `dictionary_confirmed` vs `heuristic_pattern` vs `unresolved` provenance, and preliminary feature inventory for Step 03.
- **Stage E:** Observational unit verification, patient vs hospitalization ID distinction, duplicate record counts, repeated hospitalization patterns, and cross-table join cardinality/unmatched key checks.
- **Stage F:** Outcome validation covering 28-day/3-month/6-month readmission and mortality, in-hospital death, event timing, missing vs unrecognized codes, Wilson CI (strictly gated on verified patient independence), cross-horizon logical consistency, and readmission specificity verification.
- **Stage G:** Descriptive missingness audit across 6 tiers (`Complete`, `Low`, `Moderate`, `Substantial`, `High`, `Very high`), provisional missing-value tokens, aggregate record missingness quantiles, and co-missingness blocks.
- **Stage H:** Preliminary data quality and plausibility audit separating documented-unit clinically impossible values from statistical extreme values (3×IQR), without mutating raw values.
- **Stage I:** Preliminary discharge-time data leakage audit classifying all variables into 6 standardized provisional statuses and exporting a Step 03 leakage candidate register.
- **Stage J:** Automated reproducible generation of Tables 1–8 (`.csv`), 6 publication-oriented aggregate figures (PNG ≥300 DPI + vector SVG), and all 10 local report files.

### Explicitly Out of Scope (Strictly Prohibited in Phase 02)
- Training any machine learning models (`Naive Bayes`, `Logistic Regression`, `Random Forest`, `XGBoost`, `LightGBM`, or any other model).
- Installing ML/DL or explainability packages (`scikit-learn`, `xgboost`, `lightgbm`, `shap`, `torch`, etc.).
- Performing SHAP analysis, feature selection, predictor-target correlations, or mutual information scoring on the full dataset.
- Performing missing-value imputation, feature scaling/normalization, oversampling/SMOTE, train/validation/test splitting, or final cohort exclusions.
- Relabeling 28-day readmission as 30-day readmission or modifying the supervisor-approved research title.
- Reading, inspecting, copying, or running AI-session pipelines on the restricted Zigong dataset.

---

## 2. Architecture & Module Design (`src/dataset_inspection/`)

| Module | Stage | Responsibility |
| :--- | :--- | :--- |
| `config.py` | Setup | Typed YAML config loader, dataclasses, config SHA-256 hashing |
| `governance.py` | Governance | Privacy-preserving logger, error sanitizer, pre/post input SHA-256 immutability guard, workspace isolation checker, offline `Agg` enforcement |
| `inventory.py` | Stage C | Recursive file discovery, SHA-256 hashing, role classification, encoding/delimiter detection, pre-pandas header checks, published dimension comparison |
| `dictionary_schema.py` | Stage D | Data dictionary parser, normalized name matching, schema profiler, 14 clinical category classifier with provenance tags |
| `identity_integrity.py` | Stage E | Patient vs hospitalization ID detection, observational unit inference, duplicates, repeated records, cross-table join cardinality |
| `outcomes.py` | Stage F | Readmission & mortality outcomes, denominators, unrecognized codes, gated Wilson CI, cross-horizon consistency, mortality-readmission overlap |
| `missingness.py` | Stage G | Table/variable/record aggregate missingness, 6 tiers, provisional missing tokens, exact & Jaccard co-missingness |
| `quality.py` | Stage H | Mixed types, parse failures, constant/near-constant, binary encoding, dates, unit-verified impossible values vs 3×IQR outliers, duplicate columns |
| `leakage.py` | Stage I | Provisional discharge-time leakage classification (`Likely identifier`, `Likely outcome`, `Likely post-prediction information`, `Timing verification required`, `No obvious leakage detected`, `Unresolved`) |
| `tables.py` | Stage J | Deterministic CSV generation for Tables 1–8 |
| `figures.py` | Stage J | Colorblind-safe academic charts (PNG ≥300 DPI + vector SVG) with synthetic watermarking when in synthetic mode |
| `reporting.py` | Stage J | Generates `dataset_inspection.json`, Markdown validation reports, CSV audits, and `execution_manifest.json` |
| `pipeline.py` | Orchestration | Executes Stages C–J deterministically with pre/post SHA-256 input verification |

---

## 3. Execution & Verification Strategy

1. **Synthetic Data & Automated Tests (Autonomous):**
   - Generate deterministic synthetic Zigong-like multi-table fixtures (`seed=42`) plus adversarial edge-case fixtures (duplicate headers, blank headers, empty files, malformed CSVs, clustered patients, unknown outcomes, cross-horizon contradictions, canary privacy values).
   - Run full `pytest` suite covering all 18 required test areas.
   - Run `python scripts/run_phase_02.py --config configs/phase_02_synthetic.yaml` and standalone report/figure regeneration scripts; verify determinism and SHA-256 input preservation.
2. **Restricted Dataset Execution (Human-Controlled Offline Only):**
   - Researcher relocates raw Zigong v1.3 files outside AI-indexed workspace directories.
   - Researcher executes `python scripts/run_phase_02.py --config configs/phase_02.yaml --data-dir "<EXTERNAL_PROTECTED_PATH>"` offline without cloud AI telemetry.
   - Researcher reviews generated reports locally in `reports/phase_02/local/` and `results/phase_02/`.
