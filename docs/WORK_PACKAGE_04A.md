# WP04-A Execution & Scientific Handoff Guide

Work Package 04-A implements **Scientific Audit, Robustness Analysis & Final Model Freeze (`E14–E20`)** strictly on verified development-only artifacts from WP01, WP02, and WP03.

- **Software & Synthetic Status**: Verified on synthetic fixtures once tests and standalone verification pass.
- **Actual Clinical Execution**: **PENDING** until the authorized human researcher executes the local offline workflow under protected data isolation.
- **Sealed Final Holdout (`splits/holdout_sealed/`)**: Remains **SEALED AND UNOPENED** throughout WP04-A (`holdout_accessed = false`, `holdout_scored = false`).

## Preserved Shortlisted Candidates (`C01–C04`)

1. **C01**: `E01_FS_B_logistic_regression` — Full FS-B L2 Logistic Regression (proposed full-feature exploratory reference).
2. **C02**: `E06_xgboost_full` — Tuned Full FS-B XGBoost (proposed tree-based comparator).
3. **C03**: `E04_logistic_regression_l1_30` — Fold-local L1 Top-30 + L2 Logistic Regression (proposed feature-efficiency candidate).
4. **C04**: `E06_nested_logistic_regression` — Complete 2-stage nested Logistic Regression procedure (proposed nested methodological comparator).

## Exact Offline Protected PowerShell Workflow

Run locally under human control outside AI indexing. Never move or expose protected outputs outside `F:\Protected_Research_Results\work_package_04a`.

```powershell
Set-Location 'F:\EngBoushra\PHD\ML\research-v3\heart-failure-research'

# 1. Execute actual WP04-A offline using verified protected WP01, WP02, and WP03 artifacts
& '.\.venv\Scripts\python.exe' '.\scripts\run_work_package_04a.py' --wp01-dir 'F:\Protected_Research_Results\work_package_01' --wp02-dir 'F:\Protected_Research_Results\work_package_02' --wp03-dir 'F:\Protected_Research_Results\work_package_03' --output-dir 'F:\Protected_Research_Results\work_package_04a' --data-mode restricted_local --authorized-offline

# 2. Resume an interrupted WP04-A run
& '.\.venv\Scripts\python.exe' '.\scripts\run_work_package_04a.py' --wp01-dir 'F:\Protected_Research_Results\work_package_01' --wp02-dir 'F:\Protected_Research_Results\work_package_02' --wp03-dir 'F:\Protected_Research_Results\work_package_03' --output-dir 'F:\Protected_Research_Results\work_package_04a' --data-mode restricted_local --authorized-offline --resume

# 3. Run standalone WP04-A verification
& '.\.venv\Scripts\python.exe' '.\scripts\verify_work_package_04a.py' --output-dir 'F:\Protected_Research_Results\work_package_04a'

# 4. Print aggregate-only scientific summary after verification passes (zero patient IDs)
& '.\.venv\Scripts\python.exe' '.\scripts\verify_work_package_04a.py' --output-dir 'F:\Protected_Research_Results\work_package_04a' --summary

# 5. Open the offline clinical timing & freeze review package
& '.\.venv\Scripts\python.exe' '.\scripts\submit_wp04a_approval.py' --output-dir 'F:\Protected_Research_Results\work_package_04a' --data-mode restricted_local --authorized-offline --show-review-package --open-browser

# 6. Submit explicit human timing & freeze approvals (and optionally run v1.1-timing-safe sensitivity)
& '.\.venv\Scripts\python.exe' '.\scripts\submit_wp04a_approval.py' --output-dir 'F:\Protected_Research_Results\work_package_04a' --data-mode restricted_local --authorized-offline --signed-timing-approval 'F:\Protected_Research_Results\work_package_04a\approval_package\signed_timing_approval.json' --signed-freeze-approval 'F:\Protected_Research_Results\work_package_04a\approval_package\signed_freeze_approval.json' --generate-freeze-package

# 7. Re-verify signed freeze package before WP04-B
& '.\.venv\Scripts\python.exe' '.\scripts\verify_work_package_04a.py' --output-dir 'F:\Protected_Research_Results\work_package_04a' --summary

# Optional: deterministically regenerate all 8 PNG (300 DPI) + SVG figures from saved tables
& '.\.venv\Scripts\python.exe' '.\scripts\regenerate_wp04a_figures.py' --output-dir 'F:\Protected_Research_Results\work_package_04a'
```

## Synthetic Verification Commands

```powershell
& '.\.venv\Scripts\python.exe' -m pytest -q
& '.\.venv\Scripts\python.exe' '.\scripts\run_work_package_04a.py' --wp01-dir '.\results\work_package_01\synthetic' --wp02-dir '.\results\work_package_02\synthetic_final' --wp03-dir '.\results\work_package_03\synthetic_final' --output-dir '.\results\work_package_04a\synthetic_final' --data-mode synthetic
& '.\.venv\Scripts\python.exe' '.\scripts\verify_work_package_04a.py' --output-dir '.\results\work_package_04a\synthetic_final' --summary
```
