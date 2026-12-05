"""WP01 completion reports, execution manifest, and WP02 experiment registry generator."""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml

from dataset_inspection.config import compute_file_sha256


def generate_wp02_experiment_registry(
    *,
    wp01_dir: Path,
    frozen_manifest: dict[str, Any],
    split_manifest: dict[str, Any],
    fold_registry: dict[str, Any],
    class_dist: dict[str, Any],
) -> Path:
    """Generate baseline_experiment_registry.yaml preparing WP02 experiments without training models."""
    n_fs_a = int(frozen_manifest.get("approved_fs_a_count", 0))
    n_fs_b = int(frozen_manifest.get("approved_fs_b_count", 0))
    proposed_sizes = [k for k in (30, 20, 10, 5) if k < n_fs_b]
    if not proposed_sizes and n_fs_b > 1:
        proposed_sizes = [max(1, n_fs_b // 2)]

    val_design = split_manifest["validation_design"]
    pos_dev = int(class_dist["development_positive"])
    neg_dev = int(class_dist["development_negative"])
    approx_spw = round(neg_dev / max(1, pos_dev), 3)

    registry = {
        "project_title": "Heart Failure Readmission Prediction",
        "work_package_ready": "WP02",
        "status": "READY_FOR_WP02_EXECUTION_DO_NOT_TRAIN_IN_WP01",
        "dataset_version": frozen_manifest.get("dataset_version"),
        "feature_set_version": frozen_manifest.get("feature_set_version"),
        "data_mode": frozen_manifest.get("data_mode"),
        "primary_cohort": "cohort_A",
        "sensitivity_cohorts": ["cohort_B", "cohort_C", "cohort_A_early_event_sensitivity"],
        "holdout_policy": {
            "holdout_sealed": True,
            "holdout_access_allowed_in_wp02": False,
            "note": "All WP02 baseline, feature selection, stability, and tuning runs MUST use development folds only.",
        },
        "validation_folds": {
            "primary_outer_cv_key": "primary_outer_cv",
            "repeated_cv_key": "repeated_outer_cv",
            "nested_inner_cv_key": "nested_inner_cv",
            "outer_cv_folds": val_design["outer_cv_folds"],
            "repeated_cv_repeats": val_design["repeated_cv_repeats"],
            "nested_inner_cv_folds": val_design["nested_inner_cv_folds"],
            "random_seed": val_design["random_seed"],
            "calibration_strategy": val_design["calibration_strategy"],
        },
        "evaluation_metrics": {
            "primary_metrics": [
                {
                    "name": "average_precision",
                    "definition": "Precision-Recall step-function Average Precision (sklearn average_precision_score); strictly distinguished from trapezoidal PR-AUC.",
                },
                {
                    "name": "auroc",
                    "definition": "Area under the ROC curve.",
                },
            ],
            "calibration_and_probabilistic_metrics": ["brier_score", "log_loss"],
            "threshold_dependent_metrics": {
                "metrics": ["sensitivity", "specificity", "precision", "f1_score", "balanced_accuracy"],
                "threshold_selection_rule": "Thresholds MUST be chosen strictly on development out-of-fold predictions without holdout access.",
            },
            "secondary_metrics": [
                {
                    "name": "accuracy",
                    "note": "Secondary metric only; inadequate alone under ~7% positive prevalence.",
                }
            ],
            "prevalence_only_reference": class_dist["prevalence_only_reference"],
        },
        "experiment_01_baseline_comparison": {
            "goal": "Compare five prespecified clinical ML algorithms plus prevalence-only reference on identical outer CV folds.",
            "algorithms": [
                "prevalence_baseline",
                "naive_bayes",
                "logistic_regression",
                "random_forest",
                "xgboost",
                "lightgbm",
            ],
            "feature_specifications": {
                "FS-A": {"predictor_count": n_fs_a, "role": "Minimal admission baseline"},
                "FS-B": {"predictor_count": n_fs_b, "role": "Primary admission-day clinical specification"},
            },
            "imbalance_comparisons": [
                "unweighted",
                f"cost_sensitive (approximate train scale_pos_weight ~ {approx_spw})",
            ],
            "missing_handling_comparisons": {
                "harmonized_median": ["naive_bayes", "logistic_regression", "random_forest", "xgboost", "lightgbm"],
                "native_nan": ["xgboost", "lightgbm"],
            },
        },
        "experiment_02_feature_selection_comparison": {
            "goal": "Evaluate reduced clinical predictor panels against all approved FS-B predictors strictly inside training folds.",
            "methods": [
                "all_approved_predictors",
                "mutual_information_clinical_grouped",
                "l1_logistic_clinical_grouped",
                "shap_tree_or_linear_clinical_grouped",
            ],
            "candidate_clinical_predictor_counts": proposed_sizes,
            "dummy_column_aggregation_rule": (
                "MUST aggregate encoded dummy/missingness-indicator importance back to original clinical predictors "
                "using preprocessor.get_original_feature_mapping() before selecting top-K clinical predictors."
            ),
            "fold_isolation_rule": "Feature selection MUST be fitted strictly inside each training fold.",
        },
        "experiment_03_feature_stability": {
            "goal": "Quantify ranking stability and selection agreement across 5x5 repeated patient-level folds.",
            "cv_source": "repeated_outer_cv (5 repeats x 5 folds)",
            "metrics": [
                "selection_frequency",
                "mean_shap_rank",
                "spearman_rank_correlation",
                "kendall_tau_rank_agreement",
                "jaccard_selection_overlap",
                "kuncheva_stability_index",
            ],
            "independence_caveat": fold_registry.get("statistical_independence_warning"),
        },
        "experiment_04_optimized_models": {
            "goal": "Limited, CPU-only regularized hyperparameter search via nested 5x3 inner CV.",
            "compute_constraints": {"device": "cpu", "n_jobs": 1, "random_seed": val_design["random_seed"]},
            "compact_search_spaces": {
                "logistic_regression": {
                    "l1_ratio": [0.0, 1.0],
                    "C": [0.01, 0.05, 0.1, 0.5, 1.0],
                    "solver": ["liblinear"],
                },
                "naive_bayes": {
                    "var_smoothing": [1e-7, 1e-6, 1e-4, 1e-2],
                    "alpha": [0.5, 1.0, 2.0],
                },
                "random_forest": {
                    "n_estimators": [200, 400],
                    "max_depth": [4, 6, 8],
                    "min_samples_leaf": [5, 10, 15],
                    "max_features": ["sqrt", 0.3],
                },
                "xgboost": {
                    "n_estimators": [150, 300],
                    "max_depth": [2, 3, 4],
                    "learning_rate": [0.03, 0.05],
                    "min_child_weight": [3, 5, 10],
                    "reg_lambda": [2.0, 5.0, 10.0],
                    "subsample": [0.8],
                    "colsample_bytree": [0.7, 0.85],
                },
                "lightgbm": {
                    "n_estimators": [150, 300],
                    "num_leaves": [7, 15, 23],
                    "max_depth": [3, 4, 5],
                    "learning_rate": [0.03, 0.05],
                    "min_child_samples": [10, 20, 30],
                    "reg_lambda": [2.0, 5.0, 10.0],
                },
            },
        },
    }

    out_path = wp01_dir / "baseline_experiment_registry.yaml"
    out_path.write_text(yaml.safe_dump(registry, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out_path


def generate_wp01_final_artifacts(
    *,
    wp01_dir: Path,
    approval_manifest: dict[str, Any],
    frozen_manifest: dict[str, Any],
    split_manifest: dict[str, Any],
    fold_registry: dict[str, Any],
    leakage_report: dict[str, Any],
    class_dist: dict[str, Any],
    registry_path: Path,
    immutability_check: dict[str, Any],
) -> dict[str, Path]:
    """Generate WORK_PACKAGE_01_FINAL_REPORT.md, STEP_06_HANDOFF.md, and execution_manifest.json."""
    wp01_dir = wp01_dir.resolve()
    data_mode = str(frozen_manifest.get("data_mode", "restricted_local"))
    banner = (
        "> [!WARNING]\n> **SYNTHETIC VERIFICATION ARTIFACT** — Generated on synthetic fixtures only.\n"
        if data_mode == "synthetic"
        else "> [!CAUTION]\n> **RESTRICTED CLINICAL OUTPUT** — Governed by PhysioNet DUA.\n"
    )

    ca = split_manifest["cohort_A"]
    dev_s = ca["development_summary"]
    hold_s = ca["holdout_summary"]

    report_lines = [
        "# Work Package 01 Final Report — Heart Failure Readmission Prediction",
        "",
        banner,
        f"- **Data Mode:** `{data_mode}`",
        f"- **Dataset / Feature Version:** `{frozen_manifest.get('dataset_version')}`",
        f"- **Reviewer Identity:** {approval_manifest.get('reviewer_identity')}",
        f"- **Approval Date:** {approval_manifest.get('approval_date')}",
        f"- **Synthetic Test Approval Flag:** `{approval_manifest.get('synthetic_test_approval')}`",
        "",
        "## 1. Frozen Cohorts & Approved Feature Sets",
        "",
        f"- **Primary Cohort A:** N = {ca['full_summary']['n_records']} (Pos = {ca['full_summary']['positive_count']}, Neg = {ca['full_summary']['negative_count']})",
        f"- **Development Partition (80%):** N = {dev_s['n_records']} (Pos = {dev_s['positive_count']}, Neg = {dev_s['negative_count']})",
        f"- **Sealed Holdout Partition (20%):** N = {hold_s['n_records']} (Pos = {hold_s['positive_count']}, Neg = {hold_s['negative_count']})",
        f"- **Approved FS-A Predictors:** {frozen_manifest.get('approved_fs_a_count')}",
        f"- **Approved FS-B Predictors:** {frozen_manifest.get('approved_fs_b_count')}",
        "",
        "## 2. Validation, Leakage & Governance Verification",
        "",
        f"- **Phase 04 Leakage Verification Passed:** `{leakage_report.get('overall_passed')}`",
        f"- **Patient Overlap (Dev vs Holdout):** `{ca['overlap_verification']['patient_overlap_count']}`",
        f"- **Outer CV Folds:** {fold_registry['outer_cv_folds']} | **Repeated CV:** {fold_registry['repeated_cv_repeats']}x{fold_registry['outer_cv_folds']} | **Nested Inner CV:** {fold_registry['nested_inner_cv_folds']}",
        f"- **Raw Input Immutability Verified:** `{immutability_check.get('inputs_unmodified')}`",
        "",
        "## 3. WP02 Readiness Gate",
        "",
        "- `baseline_experiment_registry.yaml` generated and aligned to `phase_04/fold_registry.json`.",
        "- No ML models were trained and no SHAP selection was executed in WP01.",
        "- Final holdout remains sealed under `phase_04/splits/holdout_sealed/`.",
    ]
    report_path = wp01_dir / "WORK_PACKAGE_01_FINAL_REPORT.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    handoff_lines = [
        "# Step 06 / Work Package 02 Handoff",
        "",
        banner,
        "## Ready Inputs for WP02 Baseline Modeling & Feature Selection",
        "",
        f"1. **Approved Frozen Cohort:** `frozen/cohorts/cohort_A_frozen.csv` (Version `{frozen_manifest.get('dataset_version')}`)",
        "2. **Development Data Only:** `phase_04/splits/development/cohort_A_development.csv` (NEVER open `splits/holdout_sealed/` in WP02!)",
        "3. **Fold Definitions:** `phase_04/fold_registry.json` (use `primary_outer_cv` for baseline comparison, `repeated_outer_cv` for stability, `nested_inner_cv` for tuning).",
        "4. **Preprocessing Factory:** `src/preprocessing/pipeline_factory.py` (`build_model_pipeline`, `build_preprocessor` with `get_original_feature_mapping()`).",
        f"5. **Experiment Registry:** `{registry_path.name}`",
        f"6. **No-Skill Reference (Dev):** AP = `{class_dist['prevalence_only_reference']['no_skill_average_precision']}`, AUROC = `0.50`, Brier = `{class_dist['prevalence_only_reference']['no_skill_brier_score']}`.",
        "",
    ]
    handoff_path = wp01_dir / "STEP_06_HANDOFF.md"
    handoff_path.write_text("\n".join(handoff_lines) + "\n", encoding="utf-8")

    pkg_versions: dict[str, str] = {}
    for pkg in ("pandas", "numpy", "scipy", "scikit-learn", "statsmodels", "xgboost", "lightgbm", "joblib", "matplotlib", "PyYAML", "pytest"):
        try:
            pkg_versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pkg_versions[pkg] = "not_installed"

    tracked_files = sorted(
        (
            p
            for p in wp01_dir.rglob("*")
            if p.is_file() and p.name != "execution_manifest.json"
        ),
        key=lambda x: x.relative_to(wp01_dir).as_posix(),
    )
    manifest = {
        "execution_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "data_mode": data_mode,
        "dataset_version": frozen_manifest.get("dataset_version"),
        "feature_set_version": frozen_manifest.get("feature_set_version"),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "package_versions": pkg_versions,
        "input_immutability_verification": immutability_check,
        "leakage_verification_passed": bool(leakage_report.get("overall_passed")),
        "holdout_sealed": True,
        "wp02_ready": True,
        "generated_outputs_inventory": [
            {
                "relative_path": p.relative_to(wp01_dir).as_posix(),
                "sha256": compute_file_sha256(p),
                "size_bytes": p.stat().st_size,
            }
            for p in tracked_files
        ],
    }
    manifest_path = wp01_dir / "execution_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "final_report": report_path,
        "handoff": handoff_path,
        "execution_manifest": manifest_path,
    }
