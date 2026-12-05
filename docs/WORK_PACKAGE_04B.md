# WP04-B offline execution and scientific approvals

WP04-B proposes FS-B v1.1 timing-safe for all four shortlisted candidates. The change removes the seven predictors flagged for uncertain intraday timing. The endpoint remains the dataset-defined 28-day readmission outcome, and the prediction setting is retrospective admission-day baseline assessment. The patient-level Cohort A split and development folds come from WP01. C03 remains the primary feature-efficiency candidate, with C01 as the full-feature logistic reference, C02 as the XGBoost comparator, and C04 as the nested logistic comparator. The constant reference uses development prevalence.

## Protected workstation setup

Run the following blocks from the same offline PowerShell session on the protected workstation. Use the existing WP01, WP02, WP03 and verified WP04-A directories. The stage output directories must be new. Each command has a separate entry point so a timing approval only authorizes the development revision.

~~~powershell
Set-Location 'F:\EngBoushra\PHD\ML\research-v3\heart-failure-research'
$py = '.\.venv\Scripts\python.exe'
$runner = '.\scripts\run_work_package_04b.py'
$verifier = '.\scripts\verify_work_package_04b.py'
$wp04b = 'F:\Protected_Research_Results\work_package_04b'
$timingDir = Join-Path $wp04b 'timing_review'
$revisionDir = Join-Path $wp04b 'development_v1_1'
$finalDir = Join-Path $wp04b 'final_holdout_v1_1'
$study = @(
    '--wp01-dir', 'F:\Protected_Research_Results\work_package_01',
    '--wp02-dir', 'F:\Protected_Research_Results\work_package_02',
    '--wp03-dir', 'F:\Protected_Research_Results\work_package_03',
    '--wp04a-dir', 'F:\Protected_Research_Results\work_package_04a',
    '--data-mode', 'restricted_local', '--authorized-offline'
)
& $py $runner @study prepare-timing --output-dir $timingDir
if ($LASTEXITCODE -ne 0) { throw 'Timing proposal preparation failed.' }
~~~

An authorized local administrator installs the institutionally verified public keys in `F:\Protected_Research_Results\work_package_04b\authority\allowed_signers`. OpenSSH expects one entry per principal and key in plain UTF-8 without a byte-order mark. The entries below show where to substitute each approved public key and principal. The signatures verify possession of the corresponding keys. The local authority establishes the real identities and scientific roles behind those keys. Protect the trust store and access registry with workstation permissions and keep private keys with their authorized holders.

~~~text
timing-reviewer namespaces="wp04b-timing" ssh-ed25519 <approved-timing-public-key>
freeze-reviewer namespaces="wp04b-freeze" ssh-ed25519 <approved-freeze-public-key>
~~~

## 1. Clinical timing approval and development evaluation

Read `timing_review.md` and the complete ordered allowlist in `timing_proposal.json`. Review the seven exclusions, the retrospective admission-day timing evidence, and the continuing uncertainty around intraday specimen and early-event ordering. If the exclusions are appropriate, copy `timing_approval_template.json` to `signed_timing.json` and fill in `reviewer_identity`, `approval_date` in ISO format, and the authorized OpenSSH `signer` principal. Set `decision` to `APPROVE_DEVELOPMENT_ONLY`. Leave `synthetic_test_approval` false and the embedded proposal intact. The authorized reviewer signs their completed file with their own key.

| Timing approval field | Human entry |
|---|---|
| Reviewer name and role | ____________________ |
| Authorized signer principal | ____________________ |
| Review date (YYYY-MM-DD) | ____________________ |
| Decision | Approve development evaluation / Request revision |
| Evidence reviewed | 101-predictor allowlist, seven exclusions, admission-day timing rationale and early-event caveat |

Optional review notes can be kept locally. The signed JSON carries the decision and binds it to the exact proposal.

~~~powershell
$timingApproval = Join-Path $timingDir 'signed_timing.json'
$timingSignature = $timingApproval + '.sig'
$trust = Join-Path $wp04b 'authority\allowed_signers'
$timingSigner = 'timing-reviewer'  # Substitute the approved principal.
$timingKey = Read-Host 'Full path to the authorized timing reviewer private key'
& ssh-keygen -Y sign -f $timingKey -n wp04b-timing $timingApproval
if ($LASTEXITCODE -ne 0) { throw 'Timing signature failed.' }

$timingArgs = @(
    '--allowed-signers', $trust,
    '--timing-approval', $timingApproval, '--timing-signature', $timingSignature,
    '--timing-signer', $timingSigner
)
& $py $runner @study development --output-dir $revisionDir @timingArgs
if ($LASTEXITCODE -ne 0) { throw 'Timing-safe development evaluation failed.' }
~~~

This stage fits only C01–C04 under v1.1, using frozen outer and inner patient folds. Any tuning inside an inner calibration-training split uses the existing deterministic sub-inner split rule and existing grids. It reuses the verified v1.0 OOF predictions and fold selections. C03's v1.0 full-development ranker is reproduced once to recover the encoded-coefficient count. The new full-development v1.1 fits select deployment recipes using only development data. Development output files contain aggregate results and model/feature specifications. The development tables label fold-specific calibration `nested_sigmoid`. The final tables label the single sigmoid fitted per candidate on development OOF predictions `development_oof_sigmoid`.

## 2. Scientific freeze review and verification

Review `development_report.md`, the development tables, selector diagnostic, and the exact bytes of `proposed_freeze_manifest.json`. The freeze package includes the ordered feature allowlist, model roles, full-development selected predictors and parameters, the fold recipes used to regenerate calibration-training OOF predictions, source and runtime hashes, and the planned reporting and uncertainty procedures. Review the proposed v1.1 choice for its timing justification, the prior limitations, and the development results. The primary final comparison is sigmoid-calibrated C03 minus C01 on average precision. All other contrasts are secondary and exploratory.

The freeze reviewer signs the generated manifest as-is after approving the complete specification. Its `approval_decision_if_signed` field states the consent conveyed by the detached signature. Preserve the proposed file and both detached signatures. The verifier checks timing and freeze signatures, provenance, source versions, signed development artifact hashes, and the sealed access state using metadata.

~~~powershell
$freeze = Join-Path $revisionDir 'proposed_freeze_manifest.json'
$freezeSignature = $freeze + '.sig'
$freezeSigner = 'freeze-reviewer'  # Substitute the approved principal.
$freezeKey = Read-Host 'Full path to the authorized scientific freeze reviewer private key'
& ssh-keygen -Y sign -f $freezeKey -n wp04b-freeze $freeze
if ($LASTEXITCODE -ne 0) { throw 'Freeze signature failed.' }

$freezeArgs = @(
    '--revision-dir', $revisionDir, '--freeze-signature', $freezeSignature,
    '--freeze-signer', $freezeSigner
)
& $py $verifier @study @timingArgs @freezeArgs
if ($LASTEXITCODE -ne 0) { throw 'Signed freeze verification failed.' }
~~~

## 3. Eventual authorized single-shot evaluation

An authorized operator runs the command below after reviewing the signed freeze verification. The final runner checks the signed inputs, refits the frozen models and their OOF-driven sigmoid calibrators using development data, and verifies the freeze again. It then records an exclusive, durable receipt under `access_registry` and reads the Cohort A holdout once. The receipt is keyed by the hash already recorded in the original WP01 manifest. An interrupted or failed run after receipt creation consumes the single-shot authorization and requires human adjudication. Preserve the receipt, logs and partial outputs as evidence. A failure before receipt creation can be resolved and retried in a new output directory after reviewing the failure. Keep the holdout accessible only to the authorized operator and use the WP04-B runner as the holdout entry point.

~~~powershell
& $py $runner @study final-holdout --output-dir $finalDir @timingArgs @freezeArgs --authorize-final-holdout-evaluation
if ($LASTEXITCODE -ne 0) { throw 'WP04-B evaluation failed. Preserve the run evidence and inspect the access registry.' }

& $py $verifier @study @timingArgs @freezeArgs --output-dir $finalDir
if ($LASTEXITCODE -ne 0) { throw 'WP04-B aggregate verification failed.' }
~~~

The final verifier validates the signed lineage, access receipt, inventory and hashes, exact table schemas, prespecified comparisons and thresholds, and arithmetic identities for paired contrasts and the prevalence baseline. Its inputs are the frozen metadata and aggregate outputs. The receipt and the workstation's access controls provide the chain of custody. Result CSVs and images should pass the applicable manuscript export review on the protected workstation.

## Aggregate files for manuscript preparation

| Stage | File | Contents |
|---|---|---|
| Development | `development_metrics.csv` | v1.0 and v1.1 OOF AP, AUROC, Brier, log loss and calibration estimates |
| Development | `development_paired_comparisons.csv` | Timing, full vs Top-30 LR, and raw vs nested sigmoid contrasts with paired intervals |
| Development | `development_selection.csv` | Original predictor counts, fold selection Jaccard and C03 padding |
| Development | `c03_full_development_selector.csv` and `c03_selector_summary.json` | Full-development Top-30 lists, nonzero vs padded flags and encoded/nonzero-original counts |
| Final holdout | `holdout_metrics.csv` | All four candidates, raw and sigmoid estimates, development prevalence reference, and Brier skill |
| Final holdout | `holdout_paired_comparisons.csv` | Prespecified paired differences and conditional intervals |
| Final holdout | `holdout_threshold_net_benefit.csv` | Net benefit at frozen fixed and development-derived thresholds |
| Final holdout | `holdout_performance.svg` and `holdout_paired_ap.svg` | Aggregate forest plots, also saved as 300-DPI PNGs |
| Both stages | `development_report.md` and `holdout_report.md` | Cohort counts, estimates, uncertainty and interpretation notes |
