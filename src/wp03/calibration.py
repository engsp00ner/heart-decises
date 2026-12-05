"""Experiment E09: Anti-leakage probability calibration (fully nested & conditional cross-fitting)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from dataset_inspection.config import compute_file_sha256
from dataset_inspection.outcomes import wilson_score_interval
from experiments.core import fit_model, metrics as wp02_metrics, rank_features
from wp03.bootstrap import safe_log_loss
from wp03.io_utils import (
    CalibrationLeakageError,
    CheckpointError,
    load_oof_csv,
    read_json,
    safe_child,
    write_csv_atomic,
    write_json,
)


def assert_disjoint_calibration_sets(
    train_patient_ids: list[str] | np.ndarray | set[str],
    eval_patient_ids: list[str] | np.ndarray | set[str],
) -> None:
    """Fail closed if any patient appears in both calibrator training and evaluation sets."""
    tr_set = {str(p).strip() for p in train_patient_ids}
    ev_set = {str(p).strip() for p in eval_patient_ids}
    overlap = tr_set & ev_set
    if overlap:
        raise CalibrationLeakageError(
            f"Calibrator leakage detected: {len(overlap)} overlapping patient(s) between fit and eval sets."
        )


def _safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p_arr = np.asarray(p, dtype=float)
    return logit(np.clip(p_arr, eps, 1.0 - eps))


class PlattCalibrator:
    """Logistic (Platt/sigmoid) recalibrator on probability log-odds with non-negative slope constraint."""

    def __init__(self, eps: float = 1e-6, ridge: float = 1e-6) -> None:
        self.eps = float(eps)
        self.ridge = float(ridge)
        self.intercept_: float = 0.0
        self.slope_: float = 1.0
        self.constant_fallback_: bool = False
        self.fitted_: bool = False

    def fit(self, p: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        p_arr = np.asarray(p, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        if len(p_arr) != len(y_arr) or len(p_arr) == 0:
            raise ValueError("PlattCalibrator requires non-empty aligned arrays")
        if not np.isfinite(p_arr).all() or ((p_arr < 0.0) | (p_arr > 1.0)).any():
            raise ValueError("PlattCalibrator inputs must be finite probabilities in [0, 1]")
        z = _safe_logit(p_arr, eps=self.eps)
        prev = float(np.clip(np.mean(y_arr), self.eps, 1.0 - self.eps))
        if float(np.std(z)) < 1e-10 or len(np.unique(y_arr)) < 2:
            self.intercept_ = float(logit(prev))
            self.slope_ = 0.0
            self.constant_fallback_ = True
            self.fitted_ = True
            return self

        def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
            a, b = float(theta[0]), float(theta[1])
            eta = np.clip(a + b * z, -30.0, 30.0)
            q = expit(eta)
            loss = float(np.sum(np.logaddexp(0.0, eta) - y_arr * eta) + 0.5 * self.ridge * (b ** 2))
            diff = q - y_arr
            grad_a = float(np.sum(diff))
            grad_b = float(np.sum(diff * z) + self.ridge * b)
            return loss, np.array([grad_a, grad_b], dtype=float)

        init = np.array([float(logit(prev)), 1.0], dtype=float)
        res = minimize(
            objective,
            init,
            jac=True,
            method="L-BFGS-B",
            bounds=[(-20.0, 20.0), (0.0, 20.0)],
        )
        self.intercept_ = float(res.x[0])
        self.slope_ = float(res.x[1])
        self.constant_fallback_ = False
        self.fitted_ = True
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("PlattCalibrator must be fitted before predict")
        z = _safe_logit(np.asarray(p, dtype=float), eps=self.eps)
        eta = np.clip(self.intercept_ + self.slope_ * z, -30.0, 30.0)
        return np.clip(expit(eta), 0.0, 1.0)

    def metadata(self) -> dict[str, Any]:
        return {
            "method": "sigmoid",
            "intercept": self.intercept_,
            "slope": self.slope_,
            "constant_fallback": self.constant_fallback_,
        }


class IsotonicCalibrator:
    """Monotonic isotonic probability calibrator bounded strictly within [0, 1]."""

    def __init__(self) -> None:
        self._iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self.fitted_: bool = False
        self.n_thresholds_: int = 0

    def fit(self, p: np.ndarray, y: np.ndarray) -> "IsotonicCalibrator":
        p_arr = np.asarray(p, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        if len(p_arr) != len(y_arr) or len(p_arr) == 0:
            raise ValueError("IsotonicCalibrator requires non-empty aligned arrays")
        if not np.isfinite(p_arr).all() or ((p_arr < 0.0) | (p_arr > 1.0)).any():
            raise ValueError("IsotonicCalibrator inputs must be finite probabilities in [0, 1]")
        self._iso.fit(p_arr, y_arr)
        self.n_thresholds_ = int(len(getattr(self._iso, "X_thresholds_", [])))
        self.fitted_ = True
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("IsotonicCalibrator must be fitted before predict")
        preds = np.asarray(self._iso.predict(np.asarray(p, dtype=float)), dtype=float)
        return np.clip(preds, 0.0, 1.0)

    def metadata(self) -> dict[str, Any]:
        return {"method": "isotonic", "n_thresholds": self.n_thresholds_}


def evaluate_calibrator_out_of_sample(
    calibrator_factory: Callable[[], PlattCalibrator | IsotonicCalibrator],
    p_train: np.ndarray,
    y_train: np.ndarray,
    train_patient_ids: list[str] | np.ndarray | set[str],
    p_eval: np.ndarray,
    eval_patient_ids: list[str] | np.ndarray | set[str],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Enforce zero patient overlap before fitting a calibrator and predicting out-of-sample."""
    assert_disjoint_calibration_sets(train_patient_ids, eval_patient_ids)
    cal = calibrator_factory()
    cal.fit(p_train, y_train)
    return cal.predict(p_eval), cal.metadata()


def compute_calibration_intercept_and_slope(
    y: np.ndarray, p: np.ndarray, eps: float = 1e-15
) -> dict[str, Any]:
    """Compute fixed-slope=1 calibration intercept and 2-parameter unconstrained logistic slope."""
    y_arr = np.asarray(y, dtype=float)
    z = _safe_logit(np.asarray(p, dtype=float), eps=eps)
    if len(np.unique(y_arr)) < 2:
        return {
            "calibration_intercept": np.nan,
            "calibration_slope": np.nan,
            "calibration_intercept_joint": np.nan,
            "slope_status": "undefined_single_class",
        }

    # 1-parameter calibration intercept with slope fixed at 1.0 (Van Calster / Steyerberg).
    def loss_int(a_arr: np.ndarray) -> tuple[float, np.ndarray]:
        eta = np.clip(float(a_arr[0]) + z, -30.0, 30.0)
        q = expit(eta)
        val = float(np.sum(np.logaddexp(0.0, eta) - y_arr * eta))
        grad = np.array([float(np.sum(q - y_arr))], dtype=float)
        return val, grad

    res_int = minimize(
        loss_int,
        np.array([0.0], dtype=float),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-25.0, 25.0)],
        options={"ftol": 1e-12, "gtol": 1e-9},
    )
    cal_intercept = float(res_int.x[0])

    if float(np.std(z)) < 1e-2:
        return {
            "calibration_intercept": cal_intercept,
            "calibration_slope": np.nan,
            "calibration_intercept_joint": cal_intercept,
            "slope_status": "undefined_constant_or_near_constant_predictions",
        }

    def loss_joint(theta: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = float(theta[0]), float(theta[1])
        eta = np.clip(a + b * z, -30.0, 30.0)
        q = expit(eta)
        val = float(np.sum(np.logaddexp(0.0, eta) - y_arr * eta))
        diff = q - y_arr
        grad = np.array([float(np.sum(diff)), float(np.sum(diff * z))], dtype=float)
        return val, grad

    res_joint = minimize(
        loss_joint,
        np.array([cal_intercept, 1.0], dtype=float),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-25.0, 25.0), (-20.0, 20.0)],
        options={"ftol": 1e-12, "gtol": 1e-9},
    )
    return {
        "calibration_intercept": cal_intercept,
        "calibration_slope": float(res_joint.x[1]),
        "calibration_intercept_joint": float(res_joint.x[0]),
        "slope_status": "estimated_mle",
    }


def compute_calibration_metrics(
    y: np.ndarray,
    p: np.ndarray,
    eps_logloss: float = 1e-15,
    eps_logit: float = 1e-15,
    ece_bins: int = 10,
) -> dict[str, Any]:
    """Compute comprehensive calibration diagnostics without altering stored predictions."""
    y_arr = np.asarray(y, dtype=int)
    p_arr = np.asarray(p, dtype=float)
    if not np.isfinite(p_arr).all() or ((p_arr < 0.0) | (p_arr > 1.0)).any():
        raise ValueError("Calibration metrics require finite probabilities in [0, 1]")

    prev = float(np.mean(y_arr))
    brier = float(brier_score_loss(y_arr, p_arr))
    brier_null = prev * (1.0 - prev)
    brier_skill = float(1.0 - brier / brier_null) if brier_null > 0 else np.nan
    ll, n_clip = safe_log_loss(y_arr, p_arr, eps=eps_logloss)
    mean_p = float(np.mean(p_arr))
    sum_p = float(np.sum(p_arr))
    oe_ratio = float(np.sum(y_arr) / sum_p) if sum_p > 1e-12 else np.nan
    citl_diff = prev - mean_p
    boundary_frac = float(np.mean((p_arr <= 1e-12) | (p_arr >= 1.0 - 1e-12)))

    slope_info = compute_calibration_intercept_and_slope(y_arr, p_arr, eps=eps_logit)

    # ECE strictly labeled as supplementary descriptive statistic only.
    try:
        bins = pd.qcut(pd.Series(p_arr), q=min(ece_bins, len(p_arr)), duplicates="drop")
        if bins.nunique(dropna=True) < 2:
            ece = abs(prev - mean_p)
            n_ece_bins = 1
        else:
            df_tmp = pd.DataFrame({"y": y_arr, "p": p_arr, "bin": bins})
            grouped = df_tmp.groupby("bin", observed=True).agg(n=("y", "count"), y_mean=("y", "mean"), p_mean=("p", "mean"))
            ece = float(np.sum((grouped["n"] / len(y_arr)) * np.abs(grouped["y_mean"] - grouped["p_mean"])))
            n_ece_bins = int(len(grouped))
    except Exception:
        ece = abs(prev - mean_p)
        n_ece_bins = 1

    return {
        "n": int(len(y_arr)),
        "events": int(np.sum(y_arr == 1)),
        "observed_event_rate": prev,
        "mean_predicted_prob": mean_p,
        "brier": brier,
        "brier_null": brier_null,
        "brier_skill_score": brier_skill,
        "log_loss": ll,
        "n_clipped_for_log_loss": n_clip,
        "calibration_intercept": slope_info["calibration_intercept"],
        "calibration_slope": slope_info["calibration_slope"],
        "calibration_intercept_joint": slope_info["calibration_intercept_joint"],
        "slope_status": slope_info["slope_status"],
        "citl_risk_diff": float(citl_diff),
        "oe_ratio": oe_ratio,
        "ece_descriptive_only": float(ece),
        "ece_effective_bins": n_ece_bins,
        "fraction_boundary_0_or_1": boundary_frac,
    }


def compute_calibration_curve(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Compute quantile-binned reliability curve points with 95% Wilson binomial intervals."""
    y_arr = np.asarray(y, dtype=int)
    p_arr = np.asarray(p, dtype=float)
    try:
        bins = pd.qcut(pd.Series(p_arr), q=min(n_bins, len(p_arr)), duplicates="drop")
        if bins.nunique(dropna=True) < 2:
            bins = pd.Series(np.zeros(len(p_arr), dtype=int))
    except Exception:
        bins = pd.Series(np.zeros(len(p_arr), dtype=int))

    df_tmp = pd.DataFrame({"y": y_arr, "p": p_arr, "bin": bins})
    rows: list[dict[str, Any]] = []
    for idx, (interval, grp) in enumerate(df_tmp.groupby("bin", observed=True)):
        n_b = int(len(grp))
        ev_b = int(grp["y"].sum())
        ci = wilson_score_interval(ev_b, n_b, 0.95)
        rows.append(
            {
                "bin_index": idx,
                "bin_label": str(interval),
                "n_bin": n_b,
                "events_bin": ev_b,
                "mean_predicted_prob": float(grp["p"].mean()),
                "observed_event_rate": float(grp["y"].mean()),
                "wilson_ci_95_lower": float(ci[0]) if ci else np.nan,
                "wilson_ci_95_upper": float(ci[1]) if ci else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _sub_inner_splits(
    pids: np.ndarray, y: np.ndarray, max_splits: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    eff_splits = min(max_splits, n_pos, n_neg)
    if eff_splits < 2:
        # Degenerate ultra-tiny synthetic fallback: single split preserving class balance if possible.
        idx = np.arange(len(y))
        if len(y) < 4:
            return [(idx, idx)]
        split_pt = max(1, len(y) // 2)
        return [(idx[:split_pt], idx[split_pt:])]
    try:
        sgkf = StratifiedGroupKFold(n_splits=eff_splits, shuffle=True, random_state=seed)
        return [(tr, va) for tr, va in sgkf.split(np.zeros((len(y), 1)), y, groups=pids)]
    except Exception:
        skf = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=seed)
        return [(tr, va) for tr, va in skf.split(np.zeros((len(y), 1)), y)]


def _fit_candidate_procedure_on_partition(
    cand_spec: dict[str, Any],
    df_all: pd.DataFrame,
    y_all: np.ndarray,
    pids_all: np.ndarray,
    records: list[Any],
    fs_b_names: list[str],
    tr_idx: np.ndarray,
    wp02_config: dict[str, Any],
    seed: int,
    sub_inner_folds: int,
    fold_seed_offset: int,
    *,
    tuning_splits: list[tuple[np.ndarray, np.ndarray]] | None = None,
    selector_diagnostics: dict[str, Any] | None = None,
) -> tuple[Any, list[str], dict[str, Any]]:
    """Refit a candidate's complete training/selection/HPO procedure strictly inside tr_idx."""
    model = cand_spec["model_family"]
    method = cand_spec["method"]
    k = int(cand_spec["k"])
    optimize = bool(cand_spec["optimize"])
    imbalance = wp02_config["imbalance_strategy"]
    shap_limit = int(wp02_config["shap_sample_size"])
    recs_all = [r for r in records if r.feature_name in fs_b_names]

    if not optimize:
        if method == "full":
            selected = list(fs_b_names)
        else:
            rank, scores = rank_features(
                method, model, recs_all, df_all.iloc[tr_idx][fs_b_names], y_all[tr_idx], seed, shap_limit,
                diagnostics=selector_diagnostics,
            )
            selected = rank[: min(k, len(rank))]
            if selector_diagnostics is not None:
                selector_diagnostics["original_predictor_scores"] = scores
        recs_sel = [r for r in records if r.feature_name in selected]
        pipe = fit_model(
            model, recs_sel, df_all.iloc[tr_idx][selected], y_all[tr_idx], seed, None, imbalance
        )
        return pipe, selected, {"model": model, "method": method, "k": k, "params": {}}

    # Nested HPO (C02) or 2-stage nested HPO + adaptive feature selection (C04) strictly inside tr_idx.
    y_tr_sub = y_all[tr_idx]
    pids_tr_sub = pids_all[tr_idx]
    local_splits = tuning_splits
    if local_splits is None:
        local_splits = _sub_inner_splits(pids_tr_sub, y_tr_sub, sub_inner_folds, seed + fold_seed_offset)
    rank_cache: dict[tuple[str, tuple[int, ...]], list[str]] = {}

    def get_selected(sel_method: str, sel_k: int, sub_tr_global: np.ndarray) -> list[str]:
        if sel_method == "full":
            return list(fs_b_names)
        cache_key = (sel_method, tuple(int(i) for i in sub_tr_global))
        if cache_key not in rank_cache:
            rank, _ = rank_features(
                sel_method,
                model,
                recs_all,
                df_all.iloc[sub_tr_global][fs_b_names],
                y_all[sub_tr_global],
                seed,
                shap_limit,
            )
            rank_cache[cache_key] = rank
        rank = rank_cache[cache_key]
        return rank[: min(sel_k, len(rank))]

    # Stage 1: choose hyperparameters on full FS-B.
    best_params: dict[str, Any] = {}
    best_ap = -1.0
    for params in wp02_config["search"][model]:
        scores: list[float] = []
        for s_tr, s_va in local_splits:
            g_tr, g_va = tr_idx[s_tr], tr_idx[s_va]
            pipe = fit_model(model, recs_all, df_all.iloc[g_tr][fs_b_names], y_all[g_tr], seed, params, imbalance)
            p_va = pipe.predict_proba(df_all.iloc[g_va][fs_b_names])[:, 1]
            if len(np.unique(y_all[g_va])) == 2:
                scores.append(float(wp02_metrics(y_all[g_va], p_va)["average_precision"]))
            else:
                scores.append(float(np.mean(y_all[g_va])))
        mean_ap = float(np.mean(scores))
        if mean_ap > best_ap:
            best_ap = mean_ap
            best_params = dict(params)

    chosen_method, chosen_k = method, k
    if method == "adaptive":
        best_stage2 = ("full", 0, best_ap)
        for strat in ("mi", "l1", "shap"):
            for count in wp02_config["counts"]:
                scores = []
                for s_tr, s_va in local_splits:
                    g_tr, g_va = tr_idx[s_tr], tr_idx[s_va]
                    sel = get_selected(strat, int(count), g_tr)
                    recs_sel = [r for r in records if r.feature_name in sel]
                    pipe = fit_model(
                        model, recs_sel, df_all.iloc[g_tr][sel], y_all[g_tr], seed, best_params, imbalance
                    )
                    p_va = pipe.predict_proba(df_all.iloc[g_va][sel])[:, 1]
                    if len(np.unique(y_all[g_va])) == 2:
                        scores.append(float(wp02_metrics(y_all[g_va], p_va)["average_precision"]))
                    else:
                        scores.append(float(np.mean(y_all[g_va])))
                m_ap = float(np.mean(scores))
                if m_ap > best_stage2[2]:
                    best_stage2 = (strat, int(count), m_ap)
        chosen_method, chosen_k = best_stage2[0], best_stage2[1]

    final_selected = get_selected(chosen_method, chosen_k, tr_idx)
    recs_final = [r for r in records if r.feature_name in final_selected]
    final_pipe = fit_model(
        model, recs_final, df_all.iloc[tr_idx][final_selected], y_all[tr_idx], seed, best_params, imbalance
    )
    return final_pipe, final_selected, {
        "model": model,
        "method": chosen_method,
        "k": chosen_k,
        "params": best_params,
    }


def _save_calibration_oof_df(
    base_oof: pd.DataFrame, calibrated_p: np.ndarray, path: Path
) -> pd.DataFrame:
    out = base_oof[["row_index", "patient_id", "y"]].copy()
    out["p"] = np.asarray(calibrated_p, dtype=float)
    out["fold"] = base_oof["fold"].astype(int)
    write_csv_atomic(out, path)
    return out


def run_nested_calibration_for_candidate(
    cand_spec: dict[str, Any],
    base_oof: pd.DataFrame,
    wp01_bundle: dict[str, Any],
    wp02_config: dict[str, Any],
    cal_cfg: dict[str, Any],
    output_dir: Path,
    run_hash: str,
    resume: bool,
) -> dict[str, Any]:
    """Run primary leak-free Track A nested calibration using inner OOF predictions per outer fold."""
    cid = cand_spec["candidate_id"]
    df_all = wp01_bundle["dev_df"]
    y_all = wp01_bundle["y"]
    pid_col = wp01_bundle["pid_col"]
    pids_all = df_all[pid_col].astype(str).str.strip().to_numpy()
    lookup = {p: idx for idx, p in enumerate(pids_all.tolist())}
    records = wp01_bundle["records"]
    fs_b_names = wp01_bundle["gate"]["approved_fs_b"]
    fold_registry = wp01_bundle["fold_registry"]
    seed = int(fold_registry["random_seed"])
    sub_inner_folds = int(cal_cfg["nested_sub_inner_folds"])
    eps_logit = float(cal_cfg["logit_eps"])

    n_dev = len(df_all)
    p_nested_sigmoid = np.full(n_dev, np.nan, dtype=float)
    p_nested_isotonic = np.full(n_dev, np.nan, dtype=float)
    fold_details: list[dict[str, Any]] = []

    for outer_fold in fold_registry["primary_outer_cv"]:
        fid = int(outer_fold["fold_id"])
        ckpt_dir = output_dir / "calibration" / "checkpoints" / f"{cid}_fold_{fid}"
        done_path = ckpt_dir / "complete.json"
        outer_cal_path = ckpt_dir / "outer_calibrated.csv"
        inner_oof_path = ckpt_dir / "inner_oof.csv"
        fold_meta_path = ckpt_dir / "fold_meta.json"

        val_outer_pids = [str(p).strip() for p in outer_fold["val_patient_ids"]]
        train_outer_pids = [str(p).strip() for p in outer_fold["train_patient_ids"]]
        assert_disjoint_calibration_sets(train_outer_pids, val_outer_pids)

        if done_path.exists():
            if not resume:
                raise CheckpointError(
                    f"Existing calibration checkpoint {cid}_fold_{fid} requires --resume or a clean output directory"
                )
            meta = read_json(done_path)
            if meta.get("run_hash") != run_hash:
                raise CheckpointError(f"Calibration checkpoint provenance mismatch for {cid}_fold_{fid}")
            for rel, expected_sha in meta.get("hashes", {}).items():
                target = safe_child(ckpt_dir, rel)
                if not target.is_file() or compute_file_sha256(target) != expected_sha:
                    raise CheckpointError(f"Corrupted calibration checkpoint file {rel} in {cid}_fold_{fid}")
            cal_fold_df = pd.read_csv(outer_cal_path, dtype={"patient_id": str}, keep_default_na=False)
            fold_meta = read_json(fold_meta_path)
            val_idx = np.array([lookup[p] for p in cal_fold_df["patient_id"].str.strip()], dtype=int)
            p_nested_sigmoid[val_idx] = cal_fold_df["p_sigmoid"].to_numpy(dtype=float)
            p_nested_isotonic[val_idx] = cal_fold_df["p_isotonic"].to_numpy(dtype=float)
            fold_details.append(fold_meta)
            continue

        # Produce inner OOF raw predictions strictly inside train_outer using frozen nested_inner_cv.
        inner_folds = fold_registry["nested_inner_cv"][f"outer_fold_{fid}"]
        inner_rows: list[dict[str, Any]] = []
        inner_recipes: list[dict[str, Any]] = []
        val_outer_set = set(val_outer_pids)

        for inner in inner_folds:
            in_id = int(inner["fold_id"])
            in_tr_pids = [str(p).strip() for p in inner["train_patient_ids"]]
            in_va_pids = [str(p).strip() for p in inner["val_patient_ids"]]
            assert_disjoint_calibration_sets(in_tr_pids, val_outer_pids)
            assert_disjoint_calibration_sets(in_va_pids, val_outer_pids)
            assert_disjoint_calibration_sets(in_tr_pids, in_va_pids)
            if (set(in_tr_pids) | set(in_va_pids)) & val_outer_set:
                raise CalibrationLeakageError("Inner calibration fold overlapped outer validation fold")

            in_tr_idx = np.array([lookup[p] for p in in_tr_pids], dtype=int)
            in_va_idx = np.array([lookup[p] for p in in_va_pids], dtype=int)
            pipe, sel_cols, recipe = _fit_candidate_procedure_on_partition(
                cand_spec,
                df_all,
                y_all,
                pids_all,
                records,
                fs_b_names,
                in_tr_idx,
                wp02_config,
                seed,
                sub_inner_folds,
                fold_seed_offset=1000 + fid * 20 + in_id,
            )
            p_in_va = pipe.predict_proba(df_all.iloc[in_va_idx][sel_cols])[:, 1]
            inner_recipes.append({"inner_fold": in_id, **recipe, "n_selected": len(sel_cols)})
            for row_i, pid_val, y_val, prob_val in zip(in_va_idx, in_va_pids, y_all[in_va_idx], p_in_va):
                inner_rows.append(
                    {
                        "row_index": int(row_i),
                        "patient_id": pid_val,
                        "y": int(y_val),
                        "p": float(prob_val),
                        "fold": in_id,
                    }
                )

        inner_oof_df = pd.DataFrame(inner_rows).sort_values("row_index").reset_index(drop=True)
        if set(inner_oof_df["patient_id"]) != set(train_outer_pids) or len(inner_oof_df) != len(train_outer_pids):
            raise CalibrationLeakageError(
                f"Inner OOF coverage mismatch for {cid} outer fold {fid}"
            )

        p_in = inner_oof_df["p"].to_numpy(dtype=float)
        y_in = inner_oof_df["y"].to_numpy(dtype=int)
        in_pids = inner_oof_df["patient_id"].tolist()

        val_mask = base_oof["fold"].to_numpy(dtype=int) == fid
        val_df_slice = base_oof.loc[val_mask].copy()
        p_out_raw = val_df_slice["p"].to_numpy(dtype=float)
        val_slice_pids = val_df_slice["patient_id"].astype(str).str.strip().tolist()

        p_out_sig, sig_meta = evaluate_calibrator_out_of_sample(
            lambda: PlattCalibrator(eps=eps_logit), p_in, y_in, in_pids, p_out_raw, val_slice_pids
        )
        p_out_iso, iso_meta = evaluate_calibrator_out_of_sample(
            lambda: IsotonicCalibrator(), p_in, y_in, in_pids, p_out_raw, val_slice_pids
        )

        val_row_indices = val_df_slice["row_index"].to_numpy(dtype=int)
        p_nested_sigmoid[val_row_indices] = p_out_sig
        p_nested_isotonic[val_row_indices] = p_out_iso

        ckpt_dir.mkdir(parents=True, exist_ok=True)
        write_csv_atomic(inner_oof_df, inner_oof_path)
        cal_fold_df = pd.DataFrame(
            {
                "row_index": val_row_indices,
                "patient_id": val_slice_pids,
                "y": val_df_slice["y"].to_numpy(dtype=int),
                "p_raw": p_out_raw,
                "p_sigmoid": p_out_sig,
                "p_isotonic": p_out_iso,
                "fold": fid,
            }
        )
        write_csv_atomic(cal_fold_df, outer_cal_path)
        fold_meta = {
            "candidate_id": cid,
            "outer_fold": fid,
            "n_inner_oof": int(len(inner_oof_df)),
            "events_inner_oof": int(np.sum(y_in)),
            "n_outer_val": int(len(val_df_slice)),
            "events_outer_val": int(val_df_slice["y"].sum()),
            "sigmoid_calibrator": sig_meta,
            "isotonic_calibrator": iso_meta,
            "inner_recipes": inner_recipes,
        }
        write_json(fold_meta_path, fold_meta)
        fold_details.append(fold_meta)
        hashes = {
            p.name: compute_file_sha256(p)
            for p in (inner_oof_path, outer_cal_path, fold_meta_path)
        }
        write_json(done_path, {"run_hash": run_hash, "hashes": hashes})

    if not np.isfinite(p_nested_sigmoid).all() or not np.isfinite(p_nested_isotonic).all():
        raise CalibrationLeakageError(f"Incomplete outer calibrated predictions for {cid}")

    return {
        "nested_sigmoid": p_nested_sigmoid,
        "nested_isotonic": p_nested_isotonic,
        "fold_details": fold_details,
    }


def run_conditional_oof_cross_fit(
    base_oof: pd.DataFrame, eps_logit: float = 1e-6
) -> dict[str, np.ndarray]:
    """Secondary Track B diagnostic: cross-fit calibrators over fixed WP02 outer OOF predictions."""
    n = len(base_oof)
    folds = base_oof["fold"].to_numpy(dtype=int)
    p_raw = base_oof["p"].to_numpy(dtype=float)
    y = base_oof["y"].to_numpy(dtype=int)
    pids = base_oof["patient_id"].astype(str).str.strip().to_numpy()

    p_cond_sig = np.full(n, np.nan, dtype=float)
    p_cond_iso = np.full(n, np.nan, dtype=float)

    for fid in sorted(np.unique(folds).tolist()):
        tr_mask = folds != fid
        va_mask = folds == fid
        sig_preds, _ = evaluate_calibrator_out_of_sample(
            lambda: PlattCalibrator(eps=eps_logit),
            p_raw[tr_mask],
            y[tr_mask],
            pids[tr_mask],
            p_raw[va_mask],
            pids[va_mask],
        )
        iso_preds, _ = evaluate_calibrator_out_of_sample(
            lambda: IsotonicCalibrator(),
            p_raw[tr_mask],
            y[tr_mask],
            pids[tr_mask],
            p_raw[va_mask],
            pids[va_mask],
        )
        p_cond_sig[va_mask] = sig_preds
        p_cond_iso[va_mask] = iso_preds

    if not np.isfinite(p_cond_sig).all() or not np.isfinite(p_cond_iso).all():
        raise CalibrationLeakageError("Incomplete conditional cross-fitted calibration predictions")

    return {"conditional_sigmoid": p_cond_sig, "conditional_isotonic": p_cond_iso}


def _paired_calibration_ci(
    y: np.ndarray,
    p_cal: np.ndarray,
    p_raw: np.ndarray,
    indices: np.ndarray,
    eps_logloss: float,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    n_rep = indices.shape[0]
    alpha = 1.0 - confidence_level
    q_low, q_high = 100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)

    brier_vals = np.empty(n_rep, dtype=float)
    ll_vals = np.empty(n_rep, dtype=float)
    dbrier_vals = np.empty(n_rep, dtype=float)
    dll_vals = np.empty(n_rep, dtype=float)

    for b in range(n_rep):
        idx = indices[b]
        yb = y[idx]
        pc = p_cal[idx]
        pr = p_raw[idx]
        b_c = float(np.mean((pc - yb) ** 2))
        b_r = float(np.mean((pr - yb) ** 2))
        pc_clip = np.clip(pc, eps_logloss, 1.0 - eps_logloss)
        pr_clip = np.clip(pr, eps_logloss, 1.0 - eps_logloss)
        l_c = float(-np.mean(yb * np.log(pc_clip) + (1 - yb) * np.log(1.0 - pc_clip)))
        l_r = float(-np.mean(yb * np.log(pr_clip) + (1 - yb) * np.log(1.0 - pr_clip)))
        brier_vals[b] = b_c
        ll_vals[b] = l_c
        dbrier_vals[b] = b_c - b_r
        dll_vals[b] = l_c - l_r

    def summarize(arr: np.ndarray) -> tuple[float, float]:
        lo, hi = np.percentile(arr, [q_low, q_high])
        return float(lo), float(hi)

    b_lo, b_hi = summarize(brier_vals)
    l_lo, l_hi = summarize(ll_vals)
    db_lo, db_hi = summarize(dbrier_vals)
    dl_lo, dl_hi = summarize(dll_vals)
    return {
        "brier_ci_lower": b_lo,
        "brier_ci_upper": b_hi,
        "log_loss_ci_lower": l_lo,
        "log_loss_ci_upper": l_hi,
        "delta_brier_vs_uncal_ci_lower": db_lo,
        "delta_brier_vs_uncal_ci_upper": db_hi,
        "delta_log_loss_vs_uncal_ci_lower": dl_lo,
        "delta_log_loss_vs_uncal_ci_upper": dl_hi,
    }


def run_e09_calibration(
    wp01_bundle: dict[str, Any],
    wp02_bundle: dict[str, Any],
    candidate_artifacts: dict[str, dict[str, Any]],
    bootstrap_indices: np.ndarray,
    config: dict[str, Any],
    output_dir: Path,
    mode: str,
    run_hash: str,
    resume: bool,
) -> dict[str, Any]:
    """Run Experiment E09 primary nested calibration and secondary conditional OOF cross-fitting."""
    cal_cfg = config["calibration"]
    wp02_config = wp02_bundle["provenance"]["config"]
    eps_ll = float(cal_cfg["log_loss_eps"])
    eps_logit = float(cal_cfg["logit_eps"])
    ece_bins = int(cal_cfg["ece_bins"])
    ordered_ids = [c["candidate_id"] for c in config["preserved_candidates"]]

    first_oof = candidate_artifacts[ordered_ids[0]]["oof_df"]
    y = first_oof["y"].to_numpy(dtype=int)
    n_bins_curve = (
        int(cal_cfg["reliability_curve_bins_large"])
        if len(y) >= int(cal_cfg["small_n_cutoff"])
        else int(cal_cfg["reliability_curve_bins_small"])
    )

    pred_dir = output_dir / "calibration" / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    calibrated_probs: dict[str, dict[str, np.ndarray]] = {}
    records_list: list[dict[str, Any]] = []
    curve_frames: list[pd.DataFrame] = []
    nested_fold_logs: dict[str, Any] = {}

    for cid in ordered_ids:
        art = candidate_artifacts[cid]
        cand_spec = art["spec"]
        base_oof = art["oof_df"]
        p_raw = base_oof["p"].to_numpy(dtype=float)

        _save_calibration_oof_df(base_oof, p_raw, pred_dir / f"{cid}_uncalibrated_oof.csv")

        track_a = run_nested_calibration_for_candidate(
            cand_spec, base_oof, wp01_bundle, wp02_config, cal_cfg, output_dir, run_hash, resume
        )
        nested_fold_logs[cid] = track_a["fold_details"]
        track_b = run_conditional_oof_cross_fit(base_oof, eps_logit=eps_logit)

        _save_calibration_oof_df(base_oof, track_a["nested_sigmoid"], pred_dir / f"{cid}_nested_sigmoid_oof.csv")
        _save_calibration_oof_df(base_oof, track_a["nested_isotonic"], pred_dir / f"{cid}_nested_isotonic_oof.csv")
        _save_calibration_oof_df(base_oof, track_b["conditional_sigmoid"], pred_dir / f"{cid}_conditional_sigmoid_oof.csv")
        _save_calibration_oof_df(base_oof, track_b["conditional_isotonic"], pred_dir / f"{cid}_conditional_isotonic_oof.csv")

        calibrated_probs[cid] = {
            "uncalibrated": p_raw,
            "nested_sigmoid": track_a["nested_sigmoid"],
            "nested_isotonic": track_a["nested_isotonic"],
            "conditional_sigmoid": track_b["conditional_sigmoid"],
            "conditional_isotonic": track_b["conditional_isotonic"],
        }

        track_specs = [
            ("uncalibrated", "uncalibrated_raw", "uncalibrated", False, p_raw),
            ("nested_sigmoid", "track_a_nested_calibration", "sigmoid", True, track_a["nested_sigmoid"]),
            ("nested_isotonic", "track_a_nested_calibration", "isotonic", True, track_a["nested_isotonic"]),
            ("conditional_sigmoid", "track_b_conditional_oof_cross_fit", "sigmoid", False, track_b["conditional_sigmoid"]),
            ("conditional_isotonic", "track_b_conditional_oof_cross_fit", "isotonic", False, track_b["conditional_isotonic"]),
        ]

        raw_cal = compute_calibration_metrics(y, p_raw, eps_logloss=eps_ll, eps_logit=eps_ll, ece_bins=ece_bins)
        for state_key, track_label, method_label, is_nested, p_vec in track_specs:
            m = compute_calibration_metrics(y, p_vec, eps_logloss=eps_ll, eps_logit=eps_ll, ece_bins=ece_bins)
            cis = _paired_calibration_ci(
                y,
                p_vec,
                p_raw,
                bootstrap_indices,
                eps_ll,
                confidence_level=float(config["bootstrap"]["confidence_level"]),
            )
            records_list.append(
                {
                    "candidate_id": cid,
                    "wp02_experiment_id": cand_spec["wp02_experiment_id"],
                    "state_key": state_key,
                    "evaluation_track": track_label,
                    "calibration_method": method_label,
                    "is_fully_nested": is_nested,
                    **m,
                    "delta_brier_vs_uncalibrated": float(m["brier"] - raw_cal["brier"]),
                    "delta_log_loss_vs_uncalibrated": float(m["log_loss"] - raw_cal["log_loss"]),
                    **cis,
                }
            )
            curve_df = compute_calibration_curve(y, p_vec, n_bins=n_bins_curve)
            curve_df.insert(0, "candidate_id", cid)
            curve_df.insert(1, "state_key", state_key)
            curve_df.insert(2, "evaluation_track", track_label)
            curve_df.insert(3, "calibration_method", method_label)
            curve_frames.append(curve_df)

    curves_all = pd.concat(curve_frames, ignore_index=True)
    write_csv_atomic(curves_all, output_dir / "calibration" / "e09_calibration_curves.csv")

    summary_doc = {
        "experiment": "E09_probability_calibration",
        "data_mode": mode,
        "anti_leakage_protocol": {
            "primary_track": "track_a_nested_calibration",
            "primary_description": (
                "Inside each outer training fold, inner-CV out-of-fold predictions are generated by refitting "
                "the complete candidate modeling, selection, and tuning procedure on frozen nested inner folds. "
                "Platt/sigmoid and isotonic calibrators are fitted solely on inner OOF predictions and evaluated "
                "on the untouched outer validation fold."
            ),
            "secondary_track": "track_b_conditional_oof_cross_fit",
            "secondary_validity_assessment": (
                "Secondary cross-fitting over fixed WP02 OOF predictions guarantees direct train/eval patient "
                "disjointness per calibration fold, but carries indirect cross-fold dependence because base models "
                "in calibration training folds were trained on patients appearing in the held-out calibration fold. "
                "Reported strictly as a conditional diagnostic, never equated to Track A nested calibration."
            ),
            "ece_caveat": "ECE is sensitive to bin boundaries under sparse events and is reported as a supplementary descriptive statistic only.",
        },
        "n_patients": int(len(y)),
        "events": int(np.sum(y)),
        "reliability_curve_bins": n_bins_curve,
        "records": records_list,
        "nested_fold_details": nested_fold_logs,
    }
    write_json(output_dir / "calibration" / "e09_calibration_summary.json", summary_doc)

    return {
        "summary": summary_doc,
        "records": records_list,
        "calibrated_probs": calibrated_probs,
        "curves_df": curves_all,
    }
