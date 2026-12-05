# WP02 execution and scientific handoff

Software implements development-only E01–E06. Actual experiments are **PENDING** until an authorized human executes the protected workflow and the standalone verifier passes. Synthetic metrics are software checks, never clinical findings. No autonomous protected execution is authorized.

## Coverage and design

- E01: Mixed Clinical Naive Bayes, L2 Logistic Regression, Random Forest, XGBoost, LightGBM, and prior-probability Dummy on both frozen FS-A and FS-B. Actual mode requires 52 and 108 original predictors, protocol v1.0, valid scientific approval and artifact hashes.
- E02: pooled OOF AP, AUROC, Brier, log loss, balanced accuracy, sensitivity, specificity, precision, F1; event counts, descriptive fold AP SD, ROC/PR plots, calibration bins, matched FS comparisons and no-skill reference. Threshold is prespecified 0.5. AP is not trapezoidal PR-AUC. No confidence interval is inferred from five folds.
- E03: TreeExplainer for the highest FS-B baseline-AP tree and LinearExplainer for LR. Explanations use at most 100 deterministic observations from the first outer training partition; backgrounds are training-only. Encoded-to-original mappings are retained. Importance averages the sum of absolute component contributions within each original predictor; beeswarms and dependence plots sum signed components. SHAP values are on each explainer's native output scale and should not be compared numerically across model families.
- E04: shortlisted tree and retained LR, full FS-B versus MI, L1-magnitude, and SHAP top 30/20/10/5 **original** predictors. Stable alphabetical tie breaking; L1 top-K may include zero coefficients when fewer than K are nonzero. All ranking is fitted on the training partition. Fixed-method comparisons are exploratory because the tree shortlist uses baseline development comparisons.
- E05: training-only SHAP ranks on the existing repeated registry (normally five repeats of five folds), top-K frequency and overlap, Spearman rank agreement, rank SD and importance SD. The `unstable_top10` flag denotes frequency between 0.2 and 0.8 and is a descriptive flag, not a significance test. Repeated patients/folds are correlated; no independent-sample inference or repeated-prediction pooling.
- E06: small JSON-prespecified tuning grids, mean inner-fold AP selection, full FS-B shortlisted-tree/LR comparisons. Additionally, **two complete prespecified nested procedures** are evaluated: LR and a tree procedure. Inside each outer training partition, choose family/parameters using full FS-B inner CV (tree families: RF, XGB, LGBM), then choose full or MI/L1/SHAP top-K using the same inner folds and chosen parameters. Every inner ranking is refitted using only inner training rows. Refit the winning recipe on outer training and predict untouched outer validation. This staged search avoids the exhaustive family × method × K × parameter product.

The two complete procedures provide outer estimates that include algorithm/feature selection. Picking the better procedure from these estimates is still exploratory. No unbiased performance claim is made for choosing the global winner. AP leads provisional nomination; AUROC, probability quality, stability, fold variability, complexity, and interpretability remain available for human scientific review. There is no automatic scientific approval.

Unweighted empirical-prevalence training is prespecified for this package; no resampling or balancing search is performed. The existing cost-sensitive factory is preserved and tested. Patient-level splits, seeds, cohorts, endpoints and eligibility are inherited without recreation. Constant/all-missing input predictors may be dropped inside training preprocessing; requested top-K counts describe original inputs, not surviving encoded columns.

## Exact protected PowerShell workflow

Run these commands locally under human control, outside the AI session, with the approved offline host and existing environment. The runner consumes only the verified WP01 development split; it does not need the raw data directory. The workflow never calls the sealed-holdout loader and never calibrates probabilities. Scientific approval/hash gates are reused, including digest verification of frozen artifacts; frozen cohorts are not deserialized by WP02.

```powershell
Set-Location 'F:\EngBoushra\PHD\ML\research-v3\heart-failure-research'

# 1. Execute actual WP02
& '.\.venv\Scripts\python.exe' '.\scripts\run_work_package_02.py' --wp01-dir 'F:\Protected_Research_Results\work_package_01' --output-dir 'F:\Protected_Research_Results\work_package_02' --data-mode restricted_local --authorized-offline

# 2. Resume with the identical source, configuration, environment and WP01 inputs
& '.\.venv\Scripts\python.exe' '.\scripts\run_work_package_02.py' --wp01-dir 'F:\Protected_Research_Results\work_package_01' --output-dir 'F:\Protected_Research_Results\work_package_02' --data-mode restricted_local --authorized-offline --resume

# 3. Verify protected artifacts
& '.\.venv\Scripts\python.exe' '.\scripts\verify_work_package_02.py' --output-dir 'F:\Protected_Research_Results\work_package_02'

# 4. Verify, then print aggregate metrics only
& '.\.venv\Scripts\python.exe' '.\scripts\verify_work_package_02.py' --output-dir 'F:\Protected_Research_Results\work_package_02' --summary

# Optional: regenerate all figures from result CSV/NPZ files without model fitting
& '.\.venv\Scripts\python.exe' '.\scripts\regenerate_wp02_figures.py' --output-dir 'F:\Protected_Research_Results\work_package_02'
```

Do not export console summaries without the institution's normal aggregate-disclosure review. All individual predictions, model files, SHAP values, SHAP training values, patient-linked fold registries, and explanation figures stay protected. Output location is enforced in restricted mode. The software's offline environment settings and path gates supplement the human-controlled host isolation; they are not a network firewall.

## Artifacts and interruption handling

Protected output root contains T01–T07 CSV tables, aggregate and fold metrics, calibration diagnostics, experiment registry, selection decisions, reproducibility provenance, execution report, WP03 handoff, stability files, protected SHAP NPZ/CSV and mappings, and 300 DPI PNG plus SVG figures. `checkpoints/<experiment>/` contains OOF CSV, fold details, serialized fold models and a completion record with hashes. `manifest.json` inventories final artifacts; `verification.json` records standalone verification. A completion record is written atomically only after that experiment finishes. Interrupted experiments are recomputed; completed experiments are reused after hash checks. Postprocessing can be repeated on resume.

Resume rejects changed configuration, dependencies, WP01 fingerprints or source, and corrupted checkpoints. Use a new output subdirectory after a deliberate protocol/software change; do not rewrite provenance to reuse incompatible checkpoints. The standalone verifier recomputes all nine metrics, validates counts, matched OOF rows and original registry fold membership, selected predictor allowlists/counts, required coverage/tables/figures, input hashes and output inventory. It does not establish scientific approval or independently prove every runtime operation; adversarial synthetic tests validate training-local execution.

## WP03 handoff

`wp03_handoff.json` points to the complete nested LR/tree procedure OOF files, fold models, and fold-specific chosen recipes. T07 contains provisional candidates. These cross-fitted development probabilities can support subsequent calibration development, but fitting and evaluating a calibrator on the same rows is optimistic. WP03 must specify additional cross-fitting/nesting for calibration evaluation, freeze its final procedure, and obtain the required final-evaluation authorization before opening the holdout. Fold-specific recipes are not a single final fitted model: WP03 must fit the frozen selection procedure on all development data when appropriate.

Open scientific issues: small event count; selection and tuning uncertainty; unstable correlated predictors; calibration and threshold choice deferred to WP03; no external validation; SHAP predictive associations have no causal interpretation. Neither synthetic success nor artifact verification resolves those issues.

## Synthetic verification commands

```powershell
& '.\.venv\Scripts\python.exe' -m pytest -q
& '.\.venv\Scripts\python.exe' '.\scripts\run_work_package_02.py' --wp01-dir '.\results\work_package_01\synthetic' --output-dir '.\results\work_package_02\synthetic_final' --data-mode synthetic
& '.\.venv\Scripts\python.exe' '.\scripts\verify_work_package_02.py' --output-dir '.\results\work_package_02\synthetic_final'
```

SHAP and its pinned dependencies were added to the existing environment and dependency files. Synthetic fixtures require the existing synthetic WP01 artifacts. No prior phase audit, raw-data inspection, cohort refreeze, split recreation, or manuscript drafting is part of this package.
