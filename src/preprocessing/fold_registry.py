"""Reproducible outer, repeated, and nested inner patient-level cross-validation fold registry."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from preprocessing.config import Phase04Config
from preprocessing.splitting import _encode_targets


def _make_sgkf_assignments(
    pids: np.ndarray,
    y: np.ndarray,
    n_splits: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Build verified non-overlapping patient-level stratified folds."""
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    effective_splits = min(n_splits, max(2, min(n_pos, n_neg)))
    if effective_splits < 2:
        raise ValueError(
            f"Cannot form >=2 stratified folds with pos={n_pos}, neg={n_neg}."
        )

    sgkf = StratifiedGroupKFold(n_splits=effective_splits, shuffle=True, random_state=seed)
    folds: list[dict[str, Any]] = []
    seen_val_pids: set[str] = set()

    for fold_idx, (tr_idx, va_idx) in enumerate(sgkf.split(np.zeros((len(y), 1)), y, groups=pids)):
        tr_pids = [str(pids[i]) for i in tr_idx]
        va_pids = [str(pids[i]) for i in va_idx]
        if set(tr_pids) & set(va_pids):
            raise RuntimeError(f"Fold {fold_idx} has train/val patient overlap.")
        seen_val_pids.update(va_pids)
        tr_pos = int(np.sum(y[tr_idx] == 1))
        va_pos = int(np.sum(y[va_idx] == 1))
        if va_pos == 0 or tr_pos == 0:
            raise ValueError(f"Fold {fold_idx} contains zero positive cases (tr_pos={tr_pos}, va_pos={va_pos}).")
        folds.append(
            {
                "fold_id": fold_idx,
                "train_patient_ids": tr_pids,
                "val_patient_ids": va_pids,
                "n_train": len(tr_pids),
                "n_val": len(va_pids),
                "train_positive_count": tr_pos,
                "train_negative_count": int(len(tr_pids) - tr_pos),
                "val_positive_count": va_pos,
                "val_negative_count": int(len(va_pids) - va_pos),
            }
        )

    if len(seen_val_pids) != len(set(pids.tolist())):
        raise RuntimeError("Validation folds do not partition all patients cleanly.")
    return folds


def build_fold_registry(
    dev_df: pd.DataFrame,
    sensitivity_dev_dfs: dict[str, pd.DataFrame],
    config: Phase04Config,
    phase04_dir: Path,
) -> tuple[dict[str, Any], Path]:
    """Create reproducible outer CV, repeated CV, nested inner CV, and sensitivity-inherited folds."""
    pid_col = config.patient_id_column
    tgt_col = config.target_column
    pids = dev_df[pid_col].astype(str).str.strip().to_numpy()
    y = _encode_targets(
        dev_df, tgt_col, config.provisional_missing_tokens, config.positive_tokens, config.negative_tokens
    )
    y_by_pid = {p: int(lbl) for p, lbl in zip(pids.tolist(), y.tolist())}

    base_seed = config.validation.random_seed
    k_outer = config.validation.outer_cv_folds
    n_repeats = config.validation.repeated_cv_repeats
    k_inner = config.validation.nested_inner_cv_folds

    repeated_cv: dict[str, list[dict[str, Any]]] = {}
    for rep in range(n_repeats):
        rep_seed = base_seed + rep
        repeated_cv[f"repeat_{rep}"] = _make_sgkf_assignments(pids, y, k_outer, rep_seed)

    primary_outer_cv = repeated_cv["repeat_0"]

    # Nested inner CV strictly inside each repeat_0 outer training fold (never touches outer val fold!)
    nested_inner_cv: dict[str, list[dict[str, Any]]] = {}
    for outer_fold in primary_outer_cv:
        fid = outer_fold["fold_id"]
        tr_pids = np.asarray(outer_fold["train_patient_ids"], dtype=str)
        tr_y = np.asarray([y_by_pid[p] for p in tr_pids.tolist()], dtype=int)
        outer_val_set = set(outer_fold["val_patient_ids"])
        inner_folds = _make_sgkf_assignments(
            tr_pids, tr_y, k_inner, base_seed + 100 + fid
        )
        for inf in inner_folds:
            if (set(inf["train_patient_ids"]) | set(inf["val_patient_ids"])) & outer_val_set:
                raise RuntimeError(f"Nested inner fold touched outer val fold {fid}!")
        nested_inner_cv[f"outer_fold_{fid}"] = inner_folds

    # Project repeat_0 and all repeated folds onto sensitivity cohorts by patient ID inheritance
    sensitivity_folds: dict[str, Any] = {}
    for c_key, sdf in sensitivity_dev_dfs.items():
        s_pids_set = set(sdf[pid_col].astype(str).str.strip().tolist())
        s_y = _encode_targets(
            sdf, tgt_col, config.provisional_missing_tokens, config.positive_tokens, config.negative_tokens
        )
        s_y_by_pid = {
            str(p).strip(): int(lbl) for p, lbl in zip(sdf[pid_col].tolist(), s_y.tolist())
        }
        s_repeats: dict[str, list[dict[str, Any]]] = {}
        for rep_name, outer_folds in repeated_cv.items():
            projected: list[dict[str, Any]] = []
            for f in outer_folds:
                tr = [p for p in f["train_patient_ids"] if p in s_pids_set]
                va = [p for p in f["val_patient_ids"] if p in s_pids_set]
                tr_pos = sum(s_y_by_pid[p] for p in tr)
                va_pos = sum(s_y_by_pid[p] for p in va)
                projected.append(
                    {
                        "fold_id": f["fold_id"],
                        "train_patient_ids": tr,
                        "val_patient_ids": va,
                        "n_train": len(tr),
                        "n_val": len(va),
                        "train_positive_count": tr_pos,
                        "val_positive_count": va_pos,
                    }
                )
            s_repeats[rep_name] = projected
        sensitivity_folds[c_key] = s_repeats

    registry = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "grouping_identifier": pid_col,
        "random_seed": base_seed,
        "outer_cv_folds": k_outer,
        "repeated_cv_repeats": n_repeats,
        "nested_inner_cv_folds": k_inner,
        "development_patient_count": int(len(pids)),
        "development_positive_count": int(np.sum(y == 1)),
        "statistical_independence_warning": (
            "Repeated cross-validation generates correlated out-of-fold predictions across repeats; "
            "do NOT treat repeated CV predictions as independent observations in hypothesis tests or naive pooling."
        ),
        "nested_validation_policy": (
            "Outer evaluation folds remain untouched during inner-fold hyperparameter tuning, feature selection, "
            "and cross-fitted probability calibration."
        ),
        "primary_outer_cv": primary_outer_cv,
        "repeated_outer_cv": repeated_cv,
        "nested_inner_cv": nested_inner_cv,
        "sensitivity_cohort_folds": sensitivity_folds,
    }

    out_path = phase04_dir / "fold_registry.json"
    out_path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    return registry, out_path
