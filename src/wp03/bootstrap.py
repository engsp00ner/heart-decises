"""Experiment E08: Development discrimination metrics, cross-fitted operating thresholds, and paired bootstrap."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from wp03.io_utils import AuditError, write_csv_atomic, write_json, write_npz_atomic


def safe_log_loss(y: np.ndarray, p: np.ndarray, eps: float = 1e-15) -> tuple[float, int]:
    """Compute binary log loss safely without mutating original probability records."""
    y_arr = np.asarray(y, dtype=int)
    p_arr = np.asarray(p, dtype=float)
    if not np.isfinite(p_arr).all() or ((p_arr < 0.0) | (p_arr > 1.0)).any():
        raise AuditError("Probabilities must be finite and within [0, 1]")
    n_clipped = int(((p_arr < eps) | (p_arr > 1.0 - eps)).sum())
    p_clip = np.clip(p_arr, eps, 1.0 - eps)
    val = float(log_loss(y_arr, np.column_stack([1.0 - p_clip, p_clip]), labels=[0, 1]))
    return val, n_clipped


def compute_threshold_classification_metrics(
    y: np.ndarray, pred_binary: np.ndarray
) -> dict[str, Any]:
    """Compute confusion-matrix-derived classification metrics for binary predictions."""
    y_arr = np.asarray(y, dtype=int)
    pred = np.asarray(pred_binary, dtype=bool)
    tn, fp, fn, tp = confusion_matrix(y_arr, pred, labels=[0, 1]).ravel()
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else np.nan
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else np.nan
    prec = float(precision_score(y_arr, pred, zero_division=0))
    rec = float(recall_score(y_arr, pred, zero_division=0))
    f1 = float(f1_score(y_arr, pred, zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_arr, pred))
    return {
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "sensitivity": sens,
        "specificity": spec,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "balanced_accuracy": bal_acc,
        "positive_call_rate": float(np.mean(pred)),
    }


def compute_discrimination_metrics(
    y: np.ndarray, p: np.ndarray, threshold: float = 0.5, eps: float = 1e-15
) -> dict[str, Any]:
    """Compute primary discrimination and threshold metrics for finite [0, 1] probabilities."""
    y_arr = np.asarray(y, dtype=int)
    p_arr = np.asarray(p, dtype=float)
    if not np.isfinite(p_arr).all() or ((p_arr < 0.0) | (p_arr > 1.0)).any():
        raise AuditError("Probabilities must be finite and within [0, 1]")
    if len(np.unique(y_arr)) < 2:
        raise AuditError("Both outcome classes (0 and 1) are required for discrimination metrics")
    ll, n_clip = safe_log_loss(y_arr, p_arr, eps=eps)
    thresh_stats = compute_threshold_classification_metrics(y_arr, p_arr >= threshold)
    return {
        "n": int(len(y_arr)),
        "events": int(np.sum(y_arr == 1)),
        "baseline_prevalence": float(np.mean(y_arr)),
        "average_precision": float(average_precision_score(y_arr, p_arr)),
        "auroc": float(roc_auc_score(y_arr, p_arr)),
        "brier": float(brier_score_loss(y_arr, p_arr)),
        "log_loss": ll,
        "n_clipped_for_log_loss": n_clip,
        "threshold": float(threshold),
        **thresh_stats,
    }


def compute_cross_fitted_threshold_predictions(
    y: np.ndarray, p: np.ndarray, folds: np.ndarray, rule: str
) -> dict[str, Any]:
    """Select operating threshold strictly out-of-fold on training folds and evaluate on held-out folds."""
    y_arr = np.asarray(y, dtype=int)
    p_arr = np.asarray(p, dtype=float)
    fold_arr = np.asarray(folds, dtype=int)
    unique_folds = sorted(np.unique(fold_arr).tolist())
    oof_pred = np.zeros(len(y_arr), dtype=bool)
    fold_thresholds: list[float] = []

    for fid in unique_folds:
        train_mask = fold_arr != fid
        val_mask = fold_arr == fid
        y_tr, p_tr = y_arr[train_mask], p_arr[train_mask]
        if rule == "prevalence":
            thr = float(np.mean(y_tr))
        elif rule == "youden":
            fpr, tpr, thresholds = roc_curve(y_tr, p_tr)
            finite_mask = np.isfinite(thresholds)
            if not finite_mask.any():
                thr = float(np.mean(y_tr))
            else:
                j_scores = tpr[finite_mask] - fpr[finite_mask]
                cand_thrs = thresholds[finite_mask]
                best_j = float(np.max(j_scores))
                best_candidates = cand_thrs[np.isclose(j_scores, best_j, atol=1e-12)]
                thr = float(np.min(best_candidates))
        else:
            raise ValueError(f"Unsupported cross-fitted threshold rule: {rule!r}")
        fold_thresholds.append(thr)
        oof_pred[val_mask] = p_arr[val_mask] >= thr

    stats = compute_threshold_classification_metrics(y_arr, oof_pred)
    return {
        "rule": rule,
        "threshold_type": "cross_fitted_out_of_fold",
        "mean_fold_threshold": float(np.mean(fold_thresholds)),
        "sd_fold_threshold": float(np.std(fold_thresholds, ddof=1)) if len(fold_thresholds) > 1 else 0.0,
        "min_fold_threshold": float(np.min(fold_thresholds)),
        "max_fold_threshold": float(np.max(fold_thresholds)),
        **stats,
    }


def generate_paired_bootstrap_indices(
    y: np.ndarray,
    n_replicates: int = 2000,
    seed: int = 20260301,
    stratified: bool = True,
) -> np.ndarray:
    """Generate shared patient-level bootstrap index matrix (B, N) for paired evaluations."""
    y_arr = np.asarray(y, dtype=int)
    n = len(y_arr)
    if n_replicates < 1:
        raise ValueError("n_replicates must be >= 1")
    rng = np.random.default_rng(seed)
    indices = np.empty((n_replicates, n), dtype=int)

    if stratified:
        pos_idx = np.flatnonzero(y_arr == 1)
        neg_idx = np.flatnonzero(y_arr == 0)
        if len(pos_idx) == 0 or len(neg_idx) == 0:
            raise AuditError("Stratified bootstrap requires both positive and negative events")
        n_pos, n_neg = len(pos_idx), len(neg_idx)
        for b in range(n_replicates):
            sampled_pos = rng.choice(pos_idx, size=n_pos, replace=True)
            sampled_neg = rng.choice(neg_idx, size=n_neg, replace=True)
            combined = np.concatenate([sampled_pos, sampled_neg])
            rng.shuffle(combined)
            indices[b] = combined
    else:
        for b in range(n_replicates):
            indices[b] = rng.integers(0, n, size=n)

    return indices


def _kish_ess_from_indices(idx_row: np.ndarray, n: int) -> float:
    counts = np.bincount(idx_row, minlength=n).astype(float)
    sum_w = float(counts.sum())
    sum_w2 = float(np.sum(counts * counts))
    return (sum_w * sum_w) / sum_w2 if sum_w2 > 0 else 0.0


def evaluate_paired_bootstrap(
    y: np.ndarray,
    prob_map: dict[str, np.ndarray],
    indices: np.ndarray,
    confidence_level: float = 0.95,
    eps: float = 1e-15,
    sparse_event_warning_threshold: int = 200,
) -> dict[str, Any]:
    """Evaluate AP, AUROC, Brier, and Log Loss across shared bootstrap replicates."""
    y_arr = np.asarray(y, dtype=int)
    n = len(y_arr)
    n_events = int(np.sum(y_arr == 1))
    n_rep = int(indices.shape[0])
    alpha = 1.0 - confidence_level
    q_low, q_high = 100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)

    clean_probs = {k: np.asarray(v, dtype=float) for k, v in prob_map.items()}
    metric_names = ("average_precision", "auroc", "brier", "log_loss")
    arrays: dict[str, dict[str, np.ndarray]] = {
        k: {m: np.full(n_rep, np.nan, dtype=float) for m in metric_names}
        for k in clean_probs
    }

    valid_discrimination = np.zeros(n_rep, dtype=bool)
    unique_patient_counts = np.empty(n_rep, dtype=float)
    kish_ess_values = np.empty(n_rep, dtype=float)

    for b in range(n_rep):
        idx = indices[b]
        yb = y_arr[idx]
        unique_patient_counts[b] = float(len(np.unique(idx)))
        kish_ess_values[b] = _kish_ess_from_indices(idx, n)
        has_both_classes = len(np.unique(yb)) == 2
        valid_discrimination[b] = has_both_classes

        for key, p_arr in clean_probs.items():
            pb = p_arr[idx]
            arrays[key]["brier"][b] = float(np.mean((pb - yb) ** 2))
            p_clip = np.clip(pb, eps, 1.0 - eps)
            arrays[key]["log_loss"][b] = float(
                -np.mean(yb * np.log(p_clip) + (1 - yb) * np.log(1.0 - p_clip))
            )
            if has_both_classes:
                arrays[key]["average_precision"][b] = float(average_precision_score(yb, pb))
                arrays[key]["auroc"][b] = float(roc_auc_score(yb, pb))

    summaries: dict[str, dict[str, Any]] = {}
    for key, p_arr in clean_probs.items():
        point = compute_discrimination_metrics(y_arr, p_arr, threshold=0.5, eps=eps)
        metric_cis: dict[str, dict[str, Any]] = {}
        for m in metric_names:
            vals = arrays[key][m]
            finite_vals = vals[np.isfinite(vals)]
            n_valid = int(len(finite_vals))
            n_invalid = int(n_rep - n_valid)
            if n_valid >= 2:
                ci_low, ci_high = np.percentile(finite_vals, [q_low, q_high])
                boot_mean = float(np.mean(finite_vals))
                boot_se = float(np.std(finite_vals, ddof=1))
            else:
                ci_low, ci_high, boot_mean, boot_se = np.nan, np.nan, np.nan, np.nan
            metric_cis[m] = {
                "point_estimate": point[m],
                "ci_lower": float(ci_low) if np.isfinite(ci_low) else None,
                "ci_upper": float(ci_high) if np.isfinite(ci_high) else None,
                "bootstrap_mean": boot_mean if np.isfinite(boot_mean) else None,
                "bootstrap_se": boot_se if np.isfinite(boot_se) else None,
                "n_replicates_total": n_rep,
                "n_valid_replicates": n_valid,
                "n_invalid_replicates": n_invalid,
            }
        summaries[key] = {
            "point_metrics": point,
            "bootstrap_cis": metric_cis,
        }

    sparse_warning = None
    if n_events < sparse_event_warning_threshold:
        sparse_warning = (
            f"Sparse positive event count ({n_events} events out of {n} patients, prevalence={n_events/n:.4f}): "
            "precision-recall, AP, and upper-tail probability estimates carry substantial sampling variability. "
            "Resampling intervals reflect conditional OOF uncertainty only."
        )

    return {
        "n_patients": n,
        "events": n_events,
        "baseline_prevalence": float(n_events / n),
        "n_replicates_total": n_rep,
        "n_valid_discrimination_replicates": int(valid_discrimination.sum()),
        "n_invalid_discrimination_replicates": int((~valid_discrimination).sum()),
        "effective_sample_size": {
            "mean_unique_patients_per_replicate": float(np.mean(unique_patient_counts)),
            "mean_kish_ess": float(np.mean(kish_ess_values)),
            "valid_bootstrap_replicates_for_discrimination": int(valid_discrimination.sum()),
        },
        "confidence_level": confidence_level,
        "ci_type": "conditional_oof_bootstrap_ci",
        "ci_scope_warning": (
            "Conditional uncertainty interval for the available fixed development OOF predictions; "
            "does NOT capture model refitting, feature selection, hyperparameter tuning, or shortlist selection variability."
        ),
        "fold_independence_warning": (
            "The five development CV folds share overlapping training patients and are NOT treated as five independent datasets."
        ),
        "sparse_event_warning": sparse_warning,
        "summaries": summaries,
        "arrays": arrays,
    }


def run_e08_discrimination(
    candidate_artifacts: dict[str, dict[str, Any]],
    config: dict[str, Any],
    output_dir: Path,
    mode: str,
) -> dict[str, Any]:
    """Run Experiment E08 on uncalibrated development OOF predictions."""
    boot_cfg = config["bootstrap"]
    cal_cfg = config["calibration"]
    thr_cfg = config["operating_thresholds"]

    ordered_ids = [c["candidate_id"] for c in config["preserved_candidates"]]
    first_oof = candidate_artifacts[ordered_ids[0]]["oof_df"]
    y = first_oof["y"].to_numpy(dtype=int)
    folds = first_oof["fold"].to_numpy(dtype=int)
    prob_map = {
        cid: candidate_artifacts[cid]["oof_df"]["p"].to_numpy(dtype=float)
        for cid in ordered_ids
    }

    indices = generate_paired_bootstrap_indices(
        y,
        n_replicates=int(boot_cfg["n_replicates"]),
        seed=int(boot_cfg["seed"]),
        stratified=bool(boot_cfg["stratified"]),
    )
    boot_res = evaluate_paired_bootstrap(
        y,
        prob_map,
        indices,
        confidence_level=float(boot_cfg["confidence_level"]),
        eps=float(cal_cfg["log_loss_eps"]),
        sparse_event_warning_threshold=int(boot_cfg["sparse_event_warning_threshold"]),
    )

    # Operating thresholds: prespecified + cross-fitted out-of-fold rules
    thr_rows: list[dict[str, Any]] = []
    for cid in ordered_ids:
        p = prob_map[cid]
        exp_id = candidate_artifacts[cid]["spec"]["wp02_experiment_id"]
        for thr in thr_cfg["prespecified"]:
            t_stats = compute_threshold_classification_metrics(y, p >= float(thr))
            thr_rows.append(
                {
                    "candidate_id": cid,
                    "wp02_experiment_id": exp_id,
                    "rule": f"prespecified_{float(thr):.2f}",
                    "threshold_type": "prespecified_fixed",
                    "mean_fold_threshold": float(thr),
                    "sd_fold_threshold": 0.0,
                    "min_fold_threshold": float(thr),
                    "max_fold_threshold": float(thr),
                    **t_stats,
                }
            )
        for rule in thr_cfg["cross_fitted_rules"]:
            cf_stats = compute_cross_fitted_threshold_predictions(y, p, folds, rule)
            thr_rows.append(
                {
                    "candidate_id": cid,
                    "wp02_experiment_id": exp_id,
                    **cf_stats,
                }
            )
    thr_df = pd.DataFrame(thr_rows)
    write_csv_atomic(thr_df, output_dir / "discrimination" / "e08_threshold_metrics.csv")

    # Export aggregate ROC and PR curve coordinates for deterministic figure regeneration
    curve_rows: list[dict[str, Any]] = []
    for cid in ordered_ids:
        p = prob_map[cid]
        fpr, tpr, roc_thrs = roc_curve(y, p)
        for x_val, y_val, thr in zip(fpr, tpr, roc_thrs):
            curve_rows.append(
                {
                    "candidate_id": cid,
                    "curve_type": "roc",
                    "x": float(x_val),
                    "y": float(y_val),
                    "threshold": float(thr) if np.isfinite(thr) else None,
                }
            )
        prec, rec, pr_thrs = precision_recall_curve(y, p)
        padded_thrs = list(pr_thrs) + [None]
        for r_val, p_val, thr in zip(rec, prec, padded_thrs):
            curve_rows.append(
                {
                    "candidate_id": cid,
                    "curve_type": "pr",
                    "x": float(r_val),
                    "y": float(p_val),
                    "threshold": float(thr) if thr is not None and np.isfinite(thr) else None,
                }
            )
    write_csv_atomic(pd.DataFrame(curve_rows), output_dir / "discrimination" / "e08_roc_pr_curves.csv")

    # Save bootstrap index matrix & replicate arrays (strictly integer indices + aggregate floats)
    npz_payload: dict[str, Any] = {"bootstrap_indices": indices}
    for cid, m_dict in boot_res["arrays"].items():
        for m_name, arr in m_dict.items():
            npz_payload[f"{cid}__{m_name}"] = arr
    write_npz_atomic(output_dir / "discrimination" / "e08_bootstrap_replicates.npz", **npz_payload)

    summary_doc = {
        "experiment": "E08_discrimination_and_uncertainty",
        "data_mode": mode,
        "bootstrap_seed": int(boot_cfg["seed"]),
        "bootstrap_stratified": bool(boot_cfg["stratified"]),
        "n_patients": boot_res["n_patients"],
        "events": boot_res["events"],
        "baseline_prevalence": boot_res["baseline_prevalence"],
        "n_replicates_total": boot_res["n_replicates_total"],
        "n_valid_discrimination_replicates": boot_res["n_valid_discrimination_replicates"],
        "n_invalid_discrimination_replicates": boot_res["n_invalid_discrimination_replicates"],
        "effective_sample_size": boot_res["effective_sample_size"],
        "confidence_level": boot_res["confidence_level"],
        "ci_type": boot_res["ci_type"],
        "ci_scope_warning": boot_res["ci_scope_warning"],
        "fold_independence_warning": boot_res["fold_independence_warning"],
        "sparse_event_warning": boot_res["sparse_event_warning"],
        "candidates": boot_res["summaries"],
    }
    write_json(output_dir / "discrimination" / "e08_discrimination_summary.json", summary_doc)

    return {
        "summary": summary_doc,
        "bootstrap_indices": indices,
        "bootstrap_arrays": boot_res["arrays"],
        "threshold_df": thr_df,
    }
