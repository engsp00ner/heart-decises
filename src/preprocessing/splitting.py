"""Patient-level stratified development/holdout splitting, sensitivity inheritance, and holdout sealing."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

from cohort_definition.cohort_rules import decode_binary_target
from cohort_definition.leakage_firewall import is_hard_prohibited_column
from dataset_inspection.config import compute_file_sha256
from dataset_inspection.outcomes import wilson_score_interval
from preprocessing.config import Phase04Config, ValidationDesignConfig


class HoldoutAccessViolationError(PermissionError):
    """Raised whenever code attempts to read sealed holdout records without final-evaluation authorization."""


def _encode_targets(
    df: pd.DataFrame,
    target_col: str,
    provisional_tokens: tuple[str, ...],
    pos_tokens: tuple[str, ...],
    neg_tokens: tuple[str, ...],
) -> np.ndarray:
    prov = set(provisional_tokens)
    pos = set(pos_tokens)
    neg = set(neg_tokens)
    encoded: list[int] = []
    for raw in df[target_col].tolist():
        val, _ = decode_binary_target(raw, prov, pos, neg)
        if val is None:
            raise ValueError("Frozen cohort contains invalid or missing target values.")
        encoded.append(val)
    return np.asarray(encoded, dtype=int)


def _compute_split_summary(y: np.ndarray, confidence_level: float = 0.95) -> dict[str, Any]:
    n = int(len(y))
    pos = int(np.sum(y == 1))
    neg = int(n - pos)
    prev = float(pos / n) if n > 0 else 0.0
    ci = wilson_score_interval(pos, n, confidence_level)
    return {
        "n_records": n,
        "positive_count": pos,
        "negative_count": neg,
        "positive_prevalence": round(prev, 6),
        "wilson_ci_95_lower": round(ci[0], 6) if ci else None,
        "wilson_ci_95_upper": round(ci[1], 6) if ci else None,
        "imbalance_ratio_neg_to_pos": round(neg / pos, 4) if pos > 0 else None,
    }


def _evaluate_positive_event_feasibility(
    full_summary: dict[str, Any],
    dev_summary: dict[str, Any],
    holdout_summary: dict[str, Any],
    val_config: ValidationDesignConfig,
) -> dict[str, Any]:
    """Assess statistical feasibility of positive event counts across dev, holdout, and CV folds."""
    dev_pos = dev_summary["positive_count"]
    hold_pos = holdout_summary["positive_count"]
    k = val_config.outer_cv_folds
    approx_val_fold_pos = round(dev_pos / max(1, k), 2)
    approx_train_fold_pos = round(dev_pos * (k - 1) / max(1, k), 2)
    hold_ci_width = (
        round((holdout_summary["wilson_ci_95_upper"] - holdout_summary["wilson_ci_95_lower"]) * 100.0, 2)
        if holdout_summary["wilson_ci_95_upper"] is not None
        else None
    )
    return {
        "total_positive_events": full_summary["positive_count"],
        "development_positive_events": dev_pos,
        "holdout_positive_events": hold_pos,
        "outer_cv_folds": k,
        "expected_positives_per_outer_val_fold": approx_val_fold_pos,
        "expected_positives_per_outer_train_fold": approx_train_fold_pos,
        "holdout_prevalence_95_ci_width_pct_pts": hold_ci_width,
        "separate_calibration_partition_rejected": True,
        "calibration_design_rationale": (
            "Carving a separate calibration holdout from development data would reduce training positives "
            "below ~90 and yield unstable calibration bins; cross-fitted out-of-fold (OOF) predictions on "
            "the 5-fold development CV preserve full training power without leakage."
        ),
        "holdout_uncertainty_acknowledgment": (
            f"With {hold_pos} holdout positive events, holdout discrimination and calibration metrics carry "
            "meaningful sampling uncertainty; bootstrap confidence intervals will be reported in WP03."
        ),
    }


def create_patient_level_splits(
    cohort_a_df: pd.DataFrame,
    config: Phase04Config,
    phase04_dir: Path,
) -> dict[str, Any]:
    """Create reproducible patient-level stratified 80/20 development/holdout split for Cohort A."""
    pid_col = config.patient_id_column
    tgt_col = config.target_column

    if is_hard_prohibited_column(pid_col) is False:
        raise ValueError(f"Expected {pid_col!r} to be classified as prohibited predictor ID.")
    if cohort_a_df[pid_col].duplicated().any():
        raise ValueError("Primary cohort contains duplicate patient IDs; cannot split cleanly.")

    y = _encode_targets(
        cohort_a_df,
        tgt_col,
        config.provisional_missing_tokens,
        config.positive_tokens,
        config.negative_tokens,
    )
    pids = cohort_a_df[pid_col].astype(str).str.strip().to_numpy()
    n_total = len(cohort_a_df)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))

    if n_pos < 2 or n_neg < 2:
        raise ValueError(
            f"Insufficient positive ({n_pos}) or negative ({n_neg}) events for stratified splitting."
        )

    hold_frac = config.validation.holdout_fraction
    seed = config.validation.random_seed
    exact_k = int(round(1.0 / hold_frac)) if hold_frac > 0 else 5

    if abs((1.0 / exact_k) - hold_frac) < 1e-6 and min(n_pos, n_neg) >= exact_k:
        sgkf = StratifiedGroupKFold(n_splits=exact_k, shuffle=True, random_state=seed)
        train_idx, hold_idx = next(sgkf.split(np.zeros((n_total, 1)), y, groups=pids))
    else:
        sss = StratifiedShuffleSplit(
            n_splits=1, test_size=hold_frac, random_state=seed
        )
        train_idx, hold_idx = next(sss.split(np.zeros((n_total, 1)), y))

    dev_df = cohort_a_df.iloc[np.sort(train_idx)].reset_index(drop=True)
    hold_df = cohort_a_df.iloc[np.sort(hold_idx)].reset_index(drop=True)

    dev_pids = set(dev_df[pid_col].astype(str).str.strip())
    hold_pids = set(hold_df[pid_col].astype(str).str.strip())
    if dev_pids & hold_pids:
        raise RuntimeError("CRITICAL SPLIT LEAKAGE: Patient overlap detected between dev and holdout.")

    assignments: dict[str, str] = {}
    for p in dev_pids:
        assignments[p] = "development"
    for p in hold_pids:
        assignments[p] = "holdout"

    splits_dir = phase04_dir / "splits"
    dev_dir = splits_dir / "development"
    hold_dir = splits_dir / "holdout_sealed"
    dev_dir.mkdir(parents=True, exist_ok=True)
    hold_dir.mkdir(parents=True, exist_ok=True)

    dev_path = dev_dir / "cohort_A_development.csv"
    hold_path = hold_dir / "cohort_A_holdout.csv"
    dev_df.to_csv(dev_path, index=False, encoding="utf-8")
    hold_df.to_csv(hold_path, index=False, encoding="utf-8")

    # Save patient-level partition lookup inside splits/ (zero clinical features)
    assign_rows = [{"patient_id": pid, "partition": part} for pid, part in sorted(assignments.items())]
    assign_path = splits_dir / "patient_partition_assignments.csv"
    pd.DataFrame(assign_rows).to_csv(assign_path, index=False, encoding="utf-8")

    policy_path = hold_dir / "holdout_access_policy.json"
    policy_path.write_text(
        json.dumps(
            {
                "locked": True,
                "sealed_until": "ALL_WP02_AND_WP03_MODELING_DECISIONS_FROZEN",
                "prohibited_uses_before_unsealing": [
                    "feature_selection",
                    "correlation_pruning",
                    "missingness_thresholds",
                    "imputation_fitting",
                    "scaling_fitting",
                    "encoder_fitting",
                    "hyperparameter_optimization",
                    "model_selection",
                    "threshold_optimization",
                    "probability_calibration",
                    "shap_feature_ranking",
                    "exploratory_statistical_analysis",
                ],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    y_dev = _encode_targets(
        dev_df, tgt_col, config.provisional_missing_tokens, config.positive_tokens, config.negative_tokens
    )
    y_hold = _encode_targets(
        hold_df, tgt_col, config.provisional_missing_tokens, config.positive_tokens, config.negative_tokens
    )
    full_sum = _compute_split_summary(y)
    dev_sum = _compute_split_summary(y_dev)
    hold_sum = _compute_split_summary(y_hold)
    feas = _evaluate_positive_event_feasibility(full_sum, dev_sum, hold_sum, config.validation)

    return {
        "primary_cohort": "cohort_A",
        "random_seed": seed,
        "development_fraction": config.validation.development_fraction,
        "holdout_fraction": config.validation.holdout_fraction,
        "grouping_identifier": pid_col,
        "full_summary": full_sum,
        "development_summary": dev_sum,
        "holdout_summary": hold_sum,
        "positive_event_feasibility": feas,
        "overlap_verification": {
            "patient_overlap_count": len(dev_pids & hold_pids),
            "sample_overlap_count": len(set(train_idx) & set(hold_idx)),
            "union_matches_total": (len(dev_df) + len(hold_df)) == len(cohort_a_df),
            "passed": len(dev_pids & hold_pids) == 0 and (len(dev_df) + len(hold_df)) == len(cohort_a_df),
        },
        "artifact_hashes": {
            "splits/development/cohort_A_development.csv": compute_file_sha256(dev_path),
            "splits/holdout_sealed/cohort_A_holdout.csv": compute_file_sha256(hold_path),
            "splits/patient_partition_assignments.csv": compute_file_sha256(assign_path),
        },
        "patient_assignments": assignments,
    }


def inherit_sensitivity_cohort_splits(
    sensitivity_dfs: dict[str, pd.DataFrame],
    primary_assignments: dict[str, str],
    config: Phase04Config,
    phase04_dir: Path,
) -> dict[str, Any]:
    """Project Cohort A's frozen patient partition onto sensitivity cohorts without rerandomization."""
    pid_col = config.patient_id_column
    tgt_col = config.target_column
    dev_dir = phase04_dir / "splits" / "development"
    hold_dir = phase04_dir / "splits" / "holdout_sealed"
    dev_dir.mkdir(parents=True, exist_ok=True)
    hold_dir.mkdir(parents=True, exist_ok=True)

    inheritance_summaries: dict[str, Any] = {}
    artifact_hashes: dict[str, str] = {}

    for c_key, sdf in sensitivity_dfs.items():
        pids = sdf[pid_col].astype(str).str.strip().tolist()
        missing_from_primary = [p for p in pids if p not in primary_assignments]
        if missing_from_primary:
            raise ValueError(
                f"Sensitivity cohort {c_key} contains {len(missing_from_primary)} patients absent from Cohort A."
            )

        parts = [primary_assignments[p] for p in pids]
        dev_mask = [pt == "development" for pt in parts]
        hold_mask = [pt == "holdout" for pt in parts]

        s_dev = sdf.loc[dev_mask].reset_index(drop=True)
        s_hold = sdf.loc[hold_mask].reset_index(drop=True)

        s_dev_pids = set(s_dev[pid_col].astype(str).str.strip())
        s_hold_pids = set(s_hold[pid_col].astype(str).str.strip())
        if s_dev_pids & s_hold_pids:
            raise RuntimeError(f"Patient overlap in inherited split for {c_key}.")

        # Verify zero cross-contamination with Cohort A partitions
        primary_dev = {p for p, pt in primary_assignments.items() if pt == "development"}
        primary_hold = {p for p, pt in primary_assignments.items() if pt == "holdout"}
        if not s_dev_pids.issubset(primary_dev) or not s_hold_pids.issubset(primary_hold):
            raise RuntimeError(f"Cross-partition contamination detected for {c_key}.")

        dev_path = dev_dir / f"{c_key}_development.csv"
        hold_path = hold_dir / f"{c_key}_holdout.csv"
        s_dev.to_csv(dev_path, index=False, encoding="utf-8")
        s_hold.to_csv(hold_path, index=False, encoding="utf-8")

        artifact_hashes[f"splits/development/{c_key}_development.csv"] = compute_file_sha256(dev_path)
        artifact_hashes[f"splits/holdout_sealed/{c_key}_holdout.csv"] = compute_file_sha256(hold_path)

        y_dev = _encode_targets(
            s_dev, tgt_col, config.provisional_missing_tokens, config.positive_tokens, config.negative_tokens
        )
        y_hold = _encode_targets(
            s_hold, tgt_col, config.provisional_missing_tokens, config.positive_tokens, config.negative_tokens
        )
        inheritance_summaries[c_key] = {
            "total_records": int(len(sdf)),
            "development_summary": _compute_split_summary(y_dev),
            "holdout_summary": _compute_split_summary(y_hold),
            "strictly_inherited_from_cohort_A": True,
            "zero_patient_overlap": True,
        }

    return {
        "sensitivity_cohorts": inheritance_summaries,
        "artifact_hashes": artifact_hashes,
    }


def write_split_manifest(
    primary_split_result: dict[str, Any],
    sensitivity_result: dict[str, Any],
    config: Phase04Config,
    phase04_dir: Path,
) -> Path:
    """Write privacy-preserving split_manifest.json containing aggregate counts and hashes only."""
    all_hashes = {}
    all_hashes.update(primary_split_result["artifact_hashes"])
    all_hashes.update(sensitivity_result["artifact_hashes"])

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "data_mode": config.governance.data_mode,
        "validation_design": {
            "random_seed": config.validation.random_seed,
            "development_fraction": config.validation.development_fraction,
            "holdout_fraction": config.validation.holdout_fraction,
            "outer_cv_folds": config.validation.outer_cv_folds,
            "repeated_cv_repeats": config.validation.repeated_cv_repeats,
            "nested_inner_cv_folds": config.validation.nested_inner_cv_folds,
            "calibration_strategy": config.validation.calibration_strategy,
        },
        "grouping_identifier": config.patient_id_column,
        "target_column": config.target_column,
        "cohort_A": {
            "full_summary": primary_split_result["full_summary"],
            "development_summary": primary_split_result["development_summary"],
            "holdout_summary": primary_split_result["holdout_summary"],
            "positive_event_feasibility": primary_split_result["positive_event_feasibility"],
            "overlap_verification": primary_split_result["overlap_verification"],
        },
        "sensitivity_cohorts": sensitivity_result["sensitivity_cohorts"],
        "holdout_sealed": True,
        "holdout_feature_statistics_exposed": False,
        "artifact_hashes": all_hashes,
    }
    path = phase04_dir / "split_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def load_development_dataset(phase04_dir: Path, cohort_key: str = "cohort_A") -> pd.DataFrame:
    """Load ONLY the development partition for preprocessing, CV, or EDA (never accesses holdout)."""
    dev_path = phase04_dir.resolve() / "splits" / "development" / f"{cohort_key}_development.csv"
    if not dev_path.is_file():
        raise FileNotFoundError(f"Development split not found: {dev_path}")
    return pd.read_csv(dev_path, dtype=str, keep_default_na=False)


def load_sealed_holdout_dataset(
    phase04_dir: Path,
    cohort_key: str = "cohort_A",
    *,
    authorize_final_holdout_evaluation: bool = False,
    authorization_reason: str = "",
) -> pd.DataFrame:
    """Explicit holdout access gate; refuses access unless final frozen evaluation is explicitly authorized."""
    if not authorize_final_holdout_evaluation or not authorization_reason.strip():
        raise HoldoutAccessViolationError(
            "HOLDOUT PROTECTION GATE: Final holdout access is sealed until all WP02/WP03 modeling "
            "decisions are frozen. Pass authorize_final_holdout_evaluation=True with a documented reason "
            "during final evaluation only."
        )
    hold_path = phase04_dir.resolve() / "splits" / "holdout_sealed" / f"{cohort_key}_holdout.csv"
    if not hold_path.is_file():
        raise FileNotFoundError(f"Holdout split not found: {hold_path}")

    audit_log = phase04_dir.resolve() / "splits" / "holdout_sealed" / "holdout_access_audit.log"
    with audit_log.open("a", encoding="utf-8") as handle:
        handle.write(
            f"{datetime.now(timezone.utc).isoformat()} | cohort={cohort_key} | reason={authorization_reason.strip()}\n"
        )
    return pd.read_csv(hold_path, dtype=str, keep_default_na=False)
