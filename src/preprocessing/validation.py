"""Strict Phase 04 preprocessing, holdout isolation, and leakage-firewall verification."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cohort_definition.leakage_firewall import LeakageFirewallError, is_hard_prohibited_column
from preprocessing.config import Phase04Config
from preprocessing.feature_types import FeatureTypeRecord
from preprocessing.pipeline_factory import build_preprocessor
from preprocessing.splitting import HoldoutAccessViolationError, load_sealed_holdout_dataset


def _verify_prohibited_rejection(feature_type_records: list[FeatureTypeRecord]) -> bool:
    """Confirm ClinicalColumnPreprocessor fails closed if prohibited columns appear in input."""
    pre = build_preprocessor("logistic_regression", feature_type_records)
    dummy = pd.DataFrame(
        {r.feature_name: ["1"] for r in feature_type_records}
        | {
            "inpatient.number": ["P1"],
            "re.admission.within.28.days": ["0"],
            "dischargeDay": ["5"],
            "DestinationDischarge": ["Home"],
        }
    )
    try:
        pre.fit(dummy)
    except LeakageFirewallError:
        return True
    return False


def _verify_holdout_gate_sealed(phase04_dir: Path) -> bool:
    """Confirm sealed holdout loader refuses unauthorized access."""
    try:
        load_sealed_holdout_dataset(phase04_dir, "cohort_A", authorize_final_holdout_evaluation=False)
    except HoldoutAccessViolationError:
        return True
    return False


def _verify_adversarial_isolation(
    dev_df: pd.DataFrame,
    fold0: dict[str, Any],
    feature_type_records: list[FeatureTypeRecord],
    pid_col: str,
) -> bool:
    """Verify extreme unseen values in validation rows cannot perturb training-fitted preprocessor state."""
    pred_cols = [r.feature_name for r in feature_type_records]
    tr_ids = set(fold0["train_patient_ids"])
    va_ids = set(fold0["val_patient_ids"])

    df_a = dev_df.copy()
    stripped_pids = df_a[pid_col].astype(str).str.strip()
    tr_df = df_a[stripped_pids.isin(tr_ids)][pred_cols].reset_index(drop=True)
    va_df = df_a[stripped_pids.isin(va_ids)][pred_cols].reset_index(drop=True)

    va_adv = va_df.copy()
    for col in pred_cols:
        va_adv[col] = "__ADVERSARIAL_UNSEEN__" if col == pred_cols[-1] else "9999999.0"

    pre1 = build_preprocessor("logistic_regression", feature_type_records)
    pre2 = build_preprocessor("logistic_regression", feature_type_records)
    pre1.fit(tr_df)
    pre2.fit(tr_df)
    _ = pre1.transform(va_df)
    out_adv = pre2.transform(va_adv)

    same_names = pre1.output_feature_names_ == pre2.output_feature_names_
    same_num = pre1.numeric_params_ == pre2.numeric_params_
    same_nom = pre1.nominal_params_ == pre2.nominal_params_
    finite_adv = bool(np.all(np.isfinite(out_adv)))
    return bool(same_names and same_num and same_nom and finite_adv)


def validate_preprocessing_pipeline(
    *,
    dev_df: pd.DataFrame,
    fold_registry: dict[str, Any],
    approved_fs_a: list[str],
    approved_fs_b: list[str],
    feature_type_records: list[FeatureTypeRecord],
    split_manifest: dict[str, Any],
    approval_verification: dict[str, Any],
    config: Phase04Config,
    phase04_dir: Path,
) -> dict[str, Any]:
    """Run exhaustive fold-local preprocessing, mapping, edge-case, and leakage checks on dev data."""
    pid_col = config.patient_id_column
    rec_by_name = {r.feature_name: r for r in feature_type_records}
    fs_a_recs = [rec_by_name[c] for c in approved_fs_a]
    fs_b_recs = [rec_by_name[c] for c in approved_fs_b]

    prohibited_rejected = _verify_prohibited_rejection(fs_b_recs)
    holdout_gate_sealed = _verify_holdout_gate_sealed(phase04_dir)
    zero_prohibited_in_fs = not any(is_hard_prohibited_column(c) for c in approved_fs_b)
    pid_excluded = pid_col not in approved_fs_b and config.target_column not in approved_fs_b
    split_isolated = bool(split_manifest["cohort_A"]["overlap_verification"]["passed"])

    # Fold-level verification across all repeat_0 outer folds and nested inner folds
    outer_folds = fold_registry["primary_outer_cv"]
    fold_overlap_ok = all(
        len(set(f["train_patient_ids"]) & set(f["val_patient_ids"])) == 0
        and f["train_positive_count"] > 0
        and f["val_positive_count"] > 0
        for f in outer_folds
    )
    nested_ok = True
    for outer_f in outer_folds:
        outer_val = set(outer_f["val_patient_ids"])
        for inf in fold_registry["nested_inner_cv"][f"outer_fold_{outer_f['fold_id']}"]:
            if (set(inf["train_patient_ids"]) & set(inf["val_patient_ids"])) or (
                (set(inf["train_patient_ids"]) | set(inf["val_patient_ids"])) & outer_val
            ):
                nested_ok = False

    adversarial_ok = _verify_adversarial_isolation(dev_df, outer_folds[0], fs_b_recs, pid_col)

    # Validate preprocessor transforms across all 5 models on FS-A and FS-B using fold 0..k-1
    model_checks: dict[str, Any] = {}
    for fs_label, recs, allow_cols in (("FS-A", fs_a_recs, approved_fs_a), ("FS-B", fs_b_recs, approved_fs_b)):
        allow_set = set(allow_cols)
        for model_name in ("naive_bayes", "logistic_regression", "random_forest", "xgboost", "lightgbm"):
            all_folds_finite_or_valid = True
            mapping_valid = True
            deterministic_ok = True
            n_out_dims: list[int] = []

            stripped_pids = dev_df[pid_col].astype(str).str.strip()
            for fold in outer_folds:
                tr_ids = set(fold["train_patient_ids"])
                va_ids = set(fold["val_patient_ids"])
                X_tr = dev_df[stripped_pids.isin(tr_ids)][allow_cols].reset_index(drop=True)
                X_va = dev_df[stripped_pids.isin(va_ids)][allow_cols].reset_index(drop=True)

                pre1 = build_preprocessor(model_name, recs, policy=config.preprocessing)
                pre2 = build_preprocessor(model_name, recs, policy=config.preprocessing)
                pre1.fit(X_tr)
                pre2.fit(X_tr)
                out_va1 = pre1.transform(X_va)
                out_va2 = pre2.transform(X_va)

                arr1 = out_va1.to_numpy(dtype="float64") if isinstance(out_va1, pd.DataFrame) else out_va1
                arr2 = out_va2.to_numpy(dtype="float64") if isinstance(out_va2, pd.DataFrame) else out_va2

                if list(pre1.get_feature_names_out()) != list(pre2.get_feature_names_out()):
                    deterministic_ok = False
                if not np.array_equal(arr1, arr2, equal_nan=True):
                    deterministic_ok = False

                if model_name in {"naive_bayes", "logistic_regression", "random_forest"}:
                    if not np.all(np.isfinite(arr1)):
                        all_folds_finite_or_valid = False
                else:
                    # Tree native_nan allows NaN, but never +-inf
                    if np.any(np.isinf(arr1)):
                        all_folds_finite_or_valid = False

                orig_map = pre1.get_original_feature_mapping()
                if set(orig_map.keys()) != set(pre1.get_feature_names_out().tolist()) or not set(
                    orig_map.values()
                ).issubset(allow_set):
                    mapping_valid = False
                n_out_dims.append(int(arr1.shape[1]))

            key = f"{fs_label}::{model_name}"
            model_checks[key] = {
                "all_folds_valid_values": all_folds_finite_or_valid,
                "deterministic": deterministic_ok,
                "original_feature_mapping_valid": mapping_valid,
                "transformed_dim_min": min(n_out_dims),
                "transformed_dim_max": max(n_out_dims),
                "passed": all_folds_finite_or_valid and deterministic_ok and mapping_valid,
            }

    all_models_ok = all(v["passed"] for v in model_checks.values())
    overall_passed = (
        bool(approval_verification.get("gate_passed"))
        and prohibited_rejected
        and holdout_gate_sealed
        and zero_prohibited_in_fs
        and pid_excluded
        and split_isolated
        and fold_overlap_ok
        and nested_ok
        and adversarial_ok
        and all_models_ok
    )

    leakage_report = {
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "data_mode": config.governance.data_mode,
        "overall_passed": overall_passed,
        "checks": {
            "approval_gate_and_frozen_hashes_verified": bool(approval_verification.get("gate_passed")),
            "prohibited_column_injection_rejected": prohibited_rejected,
            "holdout_access_gate_sealed": holdout_gate_sealed,
            "zero_prohibited_columns_in_approved_fs": zero_prohibited_in_fs,
            "patient_id_and_target_excluded_from_predictors": pid_excluded,
            "patient_level_split_zero_overlap": split_isolated,
            "outer_cv_folds_zero_overlap_and_stratified": fold_overlap_ok,
            "nested_inner_cv_isolated_from_outer_val": nested_ok,
            "adversarial_unseen_holdout_perturbation_invariant": adversarial_ok,
            "all_model_preprocessors_verified": all_models_ok,
        },
        "model_preprocessing_checks": model_checks,
    }

    leak_path = phase04_dir / "leakage_verification_report.json"
    leak_path.write_text(json.dumps(leakage_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    md_lines = [
        "# Phase 04 Preprocessing & Leakage Verification Report",
        "",
        f"- **Data Mode:** `{config.governance.data_mode}`",
        f"- **Overall Verification Passed:** `{overall_passed}`",
        "",
        "## Governance & Isolation Checks",
        "",
    ]
    for chk, status in leakage_report["checks"].items():
        md_lines.append(f"- `{chk}`: `{status}`")
    md_lines.extend(
        [
            "",
            "## Fold-Local Model Preprocessing Verification",
            "",
            "| Feature Set :: Model | Valid Values | Deterministic | Feature Mapping | Dim Range | Status |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for k, res in model_checks.items():
        md_lines.append(
            f"| `{k}` | `{res['all_folds_valid_values']}` | `{res['deterministic']}` | "
            f"`{res['original_feature_mapping_valid']}` | {res['transformed_dim_min']}..{res['transformed_dim_max']} | "
            f"`{'PASS' if res['passed'] else 'FAIL'}` |"
        )
    md_path = phase04_dir / "preprocessing_validation_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    if not overall_passed:
        raise RuntimeError("Phase 04 preprocessing validation failed! Inspect leakage_verification_report.json.")

    return {
        "leakage_verification_report_path": str(leak_path),
        "preprocessing_validation_report_path": str(md_path),
        "leakage_report": leakage_report,
    }
