# WP03 Execution & Scientific Handoff Guide

Work Package 03 implements **Calibration, Statistical Validation & Clinical Utility** (`E07–E13`) strictly on development-only artifacts from verified WP01 and WP02.

- **Software & Synthetic Status**: Ready once tests and synthetic end-to-end verification pass.
- **Actual Clinical Execution**: **PENDING** until the authorized researcher runs the local offline workflow under protected data isolation.
- **Final Holdout (`splits/holdout_sealed/`)**: Remains **SEALED AND UNOPENED** throughout WP03.

## Preserved Shortlisted Candidates

All four candidates from WP02 remain preserved identically in `candidate_registry/candidate_registry.json`:

1. **C01** — `E01_FS_B_logistic_regression` (Tier 1: fixed L2 logistic regression on FS-B; outer-shortlisted).
2. **C02** — `E06_xgboost_full` (Tier 2: nested inner-CV tuned XGBoost on FS-B; outer tree-family shortlisted).
3. **C03** — `E04_logistic_regression_l1_30` (Tier 2: fold-local L1 Top-30 + L2 logistic regression; outer method/k shortlisted).
4. **C04** — `E06_nested_logistic_regression` (Tier 3: complete prespecified 2-stage nested logistic regression procedure).

Because C01–C04 reflect different scopes of inner tuning/selection and post-selection shortlisting, all WP03 comparisons and rankings are explicitly labeled exploratory.

## Exact Actual Protected PowerShell Workflow

Run locally under human control in the offline environment. Never expose patient-level OOF predictions or raw tables outside `F:\Protected_Research_Results\work_package_03`.

```powershell
Set-Location 'F:\EngBoushra\PHD\ML\research-v3\heart-failure-research'

# 1. Execute WP03 using verified WP01 and WP02 protected artifacts
& '.\.venv\Scripts\python.exe' '.\scripts\run_work_package_03.py' --wp01-dir 'F:\Protected_Research_Results\work_package_01' --wp02-dir 'F:\Protected_Research_Results\work_package_02' --output-dir 'F:\Protected_Research_Results\work_package_03' --data-mode restricted_local --authorized-offline

# 2. Resume an interrupted WP03 run (requires identical source, config, environment, and inputs)
& '.\.venv\Scripts\python.exe' '.\scripts\run_work_package_03.py' --wp01-dir 'F:\Protected_Research_Results\work_package_01' --wp02-dir 'F:\Protected_Research_Results\work_package_02' --output-dir 'F:\Protected_Research_Results\work_package_03' --data-mode restricted_local --authorized-offline --resume

# 3. Run the standalone WP03 verifier
& '.\.venv\Scripts\python.exe' '.\scripts\verify_work_package_03.py' --output-dir 'F:\Protected_Research_Results\work_package_03'

# 4. Verify and print aggregate-only WP03 metrics (zero patient IDs)
& '.\.venv\Scripts\python.exe' '.\scripts\verify_work_package_03.py' --output-dir 'F:\Protected_Research_Results\work_package_03' --summary

# 5. Locate the WP04 scientific handoff
Get-Item 'F:\Protected_Research_Results\work_package_03\wp04_handoff\wp04_handoff.json', 'F:\Protected_Research_Results\work_package_03\tables\T15_wp04_scientific_handoff.csv'

# Optional: deterministically regenerate all 12 PNG/SVG figures from saved tables/curves
& '.\.venv\Scripts\python.exe' '.\scripts\regenerate_wp03_figures.py' --output-dir 'F:\Protected_Research_Results\work_package_03'
```

## Synthetic Verification Commands

```powershell
& '.\.venv\Scripts\python.exe' -m pytest -q
& '.\.venv\Scripts\python.exe' '.\scripts\run_work_package_03.py' --wp01-dir '.\results\work_package_01\synthetic' --wp02-dir '.\results\work_package_02\synthetic_final' --output-dir '.\results\work_package_03\synthetic_final' --data-mode synthetic
& '.\.venv\Scripts\python.exe' '.\scripts\verify_work_package_03.py' --output-dir '.\results\work_package_03\synthetic_final' --summary
```

## Methodological & Statistical Safeguards

- **Conditional Bootstrap Intervals**: 2,000 stratified patient-level replicates (`seed=20260301`) measure uncertainty conditional on fixed development OOF predictions; they do not capture all variability from model refitting, feature selection, tuning, and shortlisting.
- **Anti-Leakage Calibration**: Track A (`track_a_nested_calibration`) generates inner-CV OOF predictions strictly inside each outer training fold, fits Platt/sigmoid and isotonic calibrators strictly on inner OOF rows, and evaluates strictly on untouched outer validation folds. Track B (`track_b_conditional_oof_cross_fit`) cross-fits over fixed WP02 OOF predictions and is labeled strictly as a secondary conditional diagnostic.
- **Multiplicity & Decision Curves**: Paired bootstrap intervals use identical resampled patient indices across models with Holm–Bonferroni exploratory adjustment. Decision Curve Analysis uses an exploratory prespecified threshold grid (`0.02–0.30`) without claiming clinical threshold validity or deployment readiness.
