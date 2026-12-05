"""Experiment E16: Development-only cohort, missingness, timing-safe, and subgroup robustness analyses."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from dataset_inspection.config import compute_file_sha256
from experiments.core import metrics as wp02_metrics, rank_features
from preprocessing.config import PreprocessingPolicyConfig
from preprocessing.pipeline_factory import build_model_pipeline
from preprocessing.transformers import ClinicalSchemaGuardTransformer, DEFAULT_PROVISIONAL_TOKENS
from wp03.bootstrap import evaluate_paired_bootstrap, generate_paired_bootstrap_indices, safe_log_loss
from wp03.calibration import (
    PlattCalibrator,
    _fit_candidate_procedure_on_partition,
    assert_disjoint_calibration_sets,
    compute_calibration_intercept_and_slope,
    evaluate_calibrator_out_of_sample,
)
from wp04a.io_utils import (
    CheckpointError,
    GovernanceError,
    add_table_metadata,
    data_source_label,
    read_json,
    safe_child,
    write_csv_atomic,
    write_json,
)

_NUMERIC_TYPES = {"continuous_numeric", "integer_count", "derived_clinical_score"}


def restrict_fold_registry_to_cohort(
    fold_registry: dict[str, Any],
    cohort_pids: set[str],
) -> dict[str, Any]:
    """Project primary_outer_cv and nested_inner_cv strictly onto eligible cohort_pids."""
    outer_out: list[dict[str, Any]] = []
    inner_out: dict[str, list[dict[str, Any]]] = {}

    for outer in fold_registry["primary_outer_cv"]:
        fid = int(outer["fold_id"])
        tr_f = [str(p).strip() for p in outer["train_patient_ids"] if str(p).strip() in cohort_pids]
        va_f = [str(p).strip() for p in outer["val_patient_ids"] if str(p).strip() in cohort_pids]
        if set(tr_f) & set(va_f):
            raise GovernanceError(f"Train/val overlap detected after restricting fold {fid}")
        if (set(tr_f) | set(va_f)) != cohort_pids:
            raise GovernanceError(f"Restricted fold {fid} does not cover eligible cohort patients")
        outer_out.append({"fold_id": fid, "train_patient_ids": tr_f, "val_patient_ids": va_f})

        outer_train_set = set(tr_f)
        inner_list: list[dict[str, Any]] = []
        for inner in fold_registry["nested_inner_cv"][f"outer_fold_{fid}"]:
            in_id = int(inner["fold_id"])
            in_tr = [str(p).strip() for p in inner["train_patient_ids"] if str(p).strip() in outer_train_set]
            in_va = [str(p).strip() for p in inner["val_patient_ids"] if str(p).strip() in outer_train_set]
            if set(in_tr) & set(in_va):
                raise GovernanceError(f"Inner train/val overlap in restricted fold {fid}.{in_id}")
            if (set(in_tr) | set(in_va)) != outer_train_set:
                raise GovernanceError(f"Restricted inner fold {fid}.{in_id} coverage mismatch")
            inner_list.append({"fold_id": in_id, "train_patient_ids": in_tr, "val_patient_ids": in_va})
        inner_out[f"outer_fold_{fid}"] = inner_list

    return {
        "random_seed": int(fold_registry["random_seed"]),
        "primary_outer_cv": outer_out,
        "nested_inner_cv": inner_out,
    }


def compute_oof_prevalence_baseline(
    y: np.ndarray,
    folds: np.ndarray,
) -> np.ndarray:
    """Compute strictly out-of-fold training prevalence baseline predictions."""
    y_arr = np.asarray(y, dtype=int)
    fold_arr = np.asarray(folds, dtype=int)
    p_prev = np.empty(len(y_arr), dtype=float)
    for fid in sorted(np.unique(fold_arr).tolist()):
        tr_mask = fold_arr != fid
        va_mask = fold_arr == fid
        if tr_mask.any():
            p_prev[va_mask] = float(np.mean(y_arr[tr_mask]))
        else:
            p_prev[va_mask] = float(np.mean(y_arr))
    return p_prev


def evaluate_binary_predictions(
    y: np.ndarray,
    p: np.ndarray,
    folds: np.ndarray | None,
    *,
    seed: int,
    n_replicates: int,
    confidence_level: float = 0.95,
    eps_ll: float = 1e-15,
    boot_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate AP, AUROC, Brier, BSS_oof, Log Loss, Calibration Slope/Intercept, and conditional 95% CIs."""
    y_arr = np.asarray(y, dtype=int)
    p_arr = np.asarray(p, dtype=float)
    n = int(len(y_arr))
    events = int(np.sum(y_arr == 1))
    prev = float(events / n) if n > 0 else np.nan
    has_both = len(np.unique(y_arr)) == 2

    if not has_both or n < 2:
        return {
            "n": n,
            "events": events,
            "prevalence_baseline": prev,
            "average_precision": np.nan,
            "ap_ci_95_lower": np.nan,
            "ap_ci_95_upper": np.nan,
            "ap_lift_over_prevalence": np.nan,
            "auroc": np.nan,
            "auroc_ci_95_lower": np.nan,
            "auroc_ci_95_upper": np.nan,
            "brier": float(brier_score_loss(y_arr, p_arr)) if n > 0 else np.nan,
            "brier_ci_95_lower": np.nan,
            "brier_ci_95_upper": np.nan,
            "brier_oof_prev_baseline": np.nan,
            "brier_skill_score_oof": np.nan,
            "log_loss": np.nan,
            "log_loss_ci_95_lower": np.nan,
            "log_loss_ci_95_upper": np.nan,
            "calibration_intercept": np.nan,
            "calibration_slope": np.nan,
            "slope_status": "undefined_single_class",
            "status": "SINGLE_CLASS_UNDEFINED_DISCRIMINATION",
        }

    if boot_indices is not None and boot_indices.shape[1] == n:
        indices = boot_indices
    else:
        indices = generate_paired_bootstrap_indices(
            y_arr, n_replicates=n_replicates, seed=seed, stratified=True
        )

    boot = evaluate_paired_bootstrap(
        y_arr,
        {"model": p_arr},
        indices,
        confidence_level=confidence_level,
        eps=eps_ll,
        sparse_event_warning_threshold=200,
    )
    pt = boot["summaries"]["model"]["point_metrics"]
    cis = boot["summaries"]["model"]["bootstrap_cis"]
    cal_info = compute_calibration_intercept_and_slope(y_arr, p_arr, eps=eps_ll)

    if folds is not None:
        p_oof_prev = compute_oof_prevalence_baseline(y_arr, folds)
    else:
        p_oof_prev = np.full(n, prev, dtype=float)
    brier_prev = float(brier_score_loss(y_arr, p_oof_prev))
    bss_oof = float(1.0 - pt["brier"] / brier_prev) if brier_prev > 0 else np.nan

    return {
        "n": n,
        "events": events,
        "prevalence_baseline": prev,
        "average_precision": float(pt["average_precision"]),
        "ap_ci_95_lower": cis["average_precision"]["ci_lower"],
        "ap_ci_95_upper": cis["average_precision"]["ci_upper"],
        "ap_lift_over_prevalence": float(pt["average_precision"] - prev),
        "auroc": float(pt["auroc"]),
        "auroc_ci_95_lower": cis["auroc"]["ci_lower"],
        "auroc_ci_95_upper": cis["auroc"]["ci_upper"],
        "brier": float(pt["brier"]),
        "brier_ci_95_lower": cis["brier"]["ci_lower"],
        "brier_ci_95_upper": cis["brier"]["ci_upper"],
        "brier_oof_prev_baseline": brier_prev,
        "brier_skill_score_oof": bss_oof,
        "log_loss": float(pt["log_loss"]),
        "log_loss_ci_95_lower": cis["log_loss"]["ci_lower"],
        "log_loss_ci_95_upper": cis["log_loss"]["ci_upper"],
        "calibration_intercept": cal_info["calibration_intercept"],
        "calibration_slope": cal_info["calibration_slope"],
        "slope_status": cal_info["slope_status"],
        "status": "AVAILABLE",
    }


def _fit_pipeline_with_overrides(
    model: str,
    records: list[Any],
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    seed: int,
    params: dict[str, Any] | None,
    imbalance: str,
    *,
    missing_strategy: str | None = None,
    add_missing_indicators: bool = True,
) -> Any:
    ratio = float((np.asarray(y_tr) == 0).sum() / max(1, (np.asarray(y_tr) == 1).sum()))
    policy = PreprocessingPolicyConfig(add_missing_indicators=add_missing_indicators)
    pipe = build_model_pipeline(
        model,
        records,
        imbalance_strategy=imbalance,
        scale_pos_weight=ratio,
        random_state=seed,
        policy=policy,
        missing_strategy=missing_strategy,
        model_params=params,
    )
    pipe.fit(X_tr, y_tr)
    return pipe


def _rank_features_with_policy(
    method: str,
    model: str,
    records: list[Any],
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    seed: int,
    shap_limit: int,
    *,
    missing_strategy: str | None = None,
    add_missing_indicators: bool = True,
) -> tuple[list[str], dict[str, float]]:
    if add_missing_indicators and missing_strategy is None:
        return rank_features(method, model, records, X_tr, y_tr, seed, shap_limit)
    names = [r.feature_name for r in records]
    ranking_model = model if method == "shap" else "logistic_regression"
    params = {"solver": "saga", "l1_ratio": 1.0, "C": 0.1, "max_iter": 5000} if method == "l1" else None
    pipe = _fit_pipeline_with_overrides(
        ranking_model,
        records,
        X_tr,
        y_tr,
        seed,
        params,
        "unweighted",
        missing_strategy=missing_strategy,
        add_missing_indicators=add_missing_indicators,
    )
    pre = pipe.named_steps["preprocessor"]
    encoded = list(pre.get_feature_names_out())
    mapping = pre.get_original_feature_mapping()
    if method == "l1":
        weights = np.abs(pipe.named_steps["model"].coef_[0])
    else:
        # Delegate standard ranking when not L1
        return rank_features(method, model, records, X_tr, y_tr, seed, shap_limit)
    scores = dict.fromkeys(names, 0.0)
    for col, weight in zip(encoded, weights):
        scores[mapping[col]] += float(weight)
    return sorted(names, key=lambda n: (-scores[n], n)), scores


def run_fold_local_refit_with_nested_sigmoid(
    cand_spec: dict[str, Any],
    df: pd.DataFrame,
    y: np.ndarray,
    pid_col: str,
    records: list[Any],
    allowed_features: list[str],
    fold_registry: dict[str, Any],
    wp02_config: dict[str, Any],
    cal_cfg: dict[str, Any],
    *,
    missing_strategy: str | None = None,
    add_missing_indicators: bool = True,
    use_registered_outer_tuning_folds: bool = False,
    outer_recipes: dict[int, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Refit a candidate strictly fold-locally (including inner nested sigmoid calibration) without holdout access."""
    pids_all = df[pid_col].astype(str).str.strip().to_numpy()
    lookup = {p: idx for idx, p in enumerate(pids_all.tolist())}
    seed = int(fold_registry["random_seed"])
    sub_inner = int(cal_cfg["nested_sub_inner_folds"])
    eps_logit = float(cal_cfg["logit_eps"])
    recs_allowed = [r for r in records if r.feature_name in set(allowed_features)]
    imbalance = wp02_config["imbalance_strategy"]
    shap_limit = int(wp02_config["shap_sample_size"])

    n_rows = len(df)
    p_raw = np.full(n_rows, np.nan, dtype=float)
    p_sig = np.full(n_rows, np.nan, dtype=float)
    fold_col = np.full(n_rows, -1, dtype=int)

    for outer in fold_registry["primary_outer_cv"]:
        fid = int(outer["fold_id"])
        tr_pids = [str(p).strip() for p in outer["train_patient_ids"]]
        va_pids = [str(p).strip() for p in outer["val_patient_ids"]]
        assert_disjoint_calibration_sets(tr_pids, va_pids)
        tr_idx = np.array([lookup[p] for p in tr_pids], dtype=int)
        va_idx = np.array([lookup[p] for p in va_pids], dtype=int)
        inner_folds = fold_registry["nested_inner_cv"][f"outer_fold_{fid}"]

        if missing_strategy is None and add_missing_indicators:
            tuning_splits = None
            if use_registered_outer_tuning_folds and cand_spec["optimize"]:
                local_lookup = {p: i for i, p in enumerate(tr_pids)}
                tuning_splits = [
                    tuple(np.array([local_lookup[str(p).strip()] for p in inner[key]], dtype=int)
                          for key in ("train_patient_ids", "val_patient_ids"))
                    for inner in inner_folds
                ]
            diagnostics = {} if outer_recipes is not None and cand_spec["method"] == "l1" else None
            pipe_out, sel_cols, recipe = _fit_candidate_procedure_on_partition(
                cand_spec,
                df,
                y,
                pids_all,
                recs_allowed,
                allowed_features,
                tr_idx,
                wp02_config,
                seed,
                sub_inner,
                fold_seed_offset=fid,
                tuning_splits=tuning_splits,
                selector_diagnostics=diagnostics,
            )
            if outer_recipes is not None:
                outer_recipes[fid] = {**recipe, "selected": sel_cols}
                if diagnostics is not None:
                    outer_recipes[fid]["selector_diagnostics"] = diagnostics
            p_va_raw = pipe_out.predict_proba(df.iloc[va_idx][sel_cols])[:, 1]
        else:
            p_va_raw, sel_cols = _fit_single_partition_with_overrides(
                cand_spec,
                df,
                y,
                pids_all,
                recs_allowed,
                allowed_features,
                tr_idx,
                va_idx,
                wp02_config,
                seed,
                sub_inner,
                fid,
                missing_strategy=missing_strategy,
                add_missing_indicators=add_missing_indicators,
            )

        p_raw[va_idx] = p_va_raw
        fold_col[va_idx] = fid

        # Inner nested OOF for Platt calibrator
        in_p_list: list[float] = []
        in_y_list: list[int] = []
        in_pid_list: list[str] = []
        for inner in inner_folds:
            in_id = int(inner["fold_id"])
            in_tr_pids = [str(p).strip() for p in inner["train_patient_ids"]]
            in_va_pids = [str(p).strip() for p in inner["val_patient_ids"]]
            assert_disjoint_calibration_sets(in_tr_pids, va_pids)
            assert_disjoint_calibration_sets(in_va_pids, va_pids)
            assert_disjoint_calibration_sets(in_tr_pids, in_va_pids)
            in_tr_idx = np.array([lookup[p] for p in in_tr_pids], dtype=int)
            in_va_idx = np.array([lookup[p] for p in in_va_pids], dtype=int)

            if missing_strategy is None and add_missing_indicators:
                pipe_in, sel_in, _ = _fit_candidate_procedure_on_partition(
                    cand_spec,
                    df,
                    y,
                    pids_all,
                    recs_allowed,
                    allowed_features,
                    in_tr_idx,
                    wp02_config,
                    seed,
                    sub_inner,
                    fold_seed_offset=1000 + fid * 20 + in_id,
                )
                p_in_va = pipe_in.predict_proba(df.iloc[in_va_idx][sel_in])[:, 1]
            else:
                p_in_va, _ = _fit_single_partition_with_overrides(
                    cand_spec,
                    df,
                    y,
                    pids_all,
                    recs_allowed,
                    allowed_features,
                    in_tr_idx,
                    in_va_idx,
                    wp02_config,
                    seed,
                    sub_inner,
                    1000 + fid * 20 + in_id,
                    missing_strategy=missing_strategy,
                    add_missing_indicators=add_missing_indicators,
                )
            in_p_list.extend(p_in_va.tolist())
            in_y_list.extend(y[in_va_idx].tolist())
            in_pid_list.extend(in_va_pids)

        p_va_sig, _ = evaluate_calibrator_out_of_sample(
            lambda: PlattCalibrator(eps=eps_logit),
            np.asarray(in_p_list, dtype=float),
            np.asarray(in_y_list, dtype=int),
            in_pid_list,
            p_va_raw,
            va_pids,
        )
        p_sig[va_idx] = p_va_sig

    if not np.isfinite(p_raw).all() or not np.isfinite(p_sig).all():
        raise CheckpointError(f"Incomplete refit predictions for {cand_spec['candidate_id']}")

    return pd.DataFrame(
        {
            "row_index": np.arange(n_rows, dtype=int),
            "patient_id": pids_all,
            "y": y.astype(int),
            "p_uncalibrated": p_raw,
            "p_nested_sigmoid": p_sig,
            "fold": fold_col,
        }
    )


def _fit_single_partition_with_overrides(
    cand_spec: dict[str, Any],
    df: pd.DataFrame,
    y: np.ndarray,
    pids_all: np.ndarray,
    recs_allowed: list[Any],
    allowed_features: list[str],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    wp02_config: dict[str, Any],
    seed: int,
    sub_inner: int,
    fold_seed_offset: int,
    *,
    missing_strategy: str | None,
    add_missing_indicators: bool,
) -> tuple[np.ndarray, list[str]]:
    model = cand_spec["model_family"]
    method = cand_spec["method"]
    k = int(cand_spec["k"])
    optimize = bool(cand_spec["optimize"])
    imbalance = wp02_config["imbalance_strategy"]
    shap_limit = int(wp02_config["shap_sample_size"])

    if not optimize:
        if method == "full":
            sel = list(allowed_features)
        else:
            rank, _ = _rank_features_with_policy(
                method,
                model,
                recs_allowed,
                df.iloc[tr_idx][allowed_features],
                y[tr_idx],
                seed,
                shap_limit,
                missing_strategy=missing_strategy,
                add_missing_indicators=add_missing_indicators,
            )
            sel = rank[: min(k, len(rank))]
        recs_sel = [r for r in recs_allowed if r.feature_name in sel]
        pipe = _fit_pipeline_with_overrides(
            model,
            recs_sel,
            df.iloc[tr_idx][sel],
            y[tr_idx],
            seed,
            None,
            imbalance,
            missing_strategy=missing_strategy,
            add_missing_indicators=add_missing_indicators,
        )
        return pipe.predict_proba(df.iloc[va_idx][sel])[:, 1], sel

    # Nested HPO inside tr_idx (e.g. C02 XGBoost harmonized_median sensitivity)
    y_tr_sub = y[tr_idx]
    pids_tr_sub = pids_all[tr_idx]
    eff_splits = min(sub_inner, int(np.sum(y_tr_sub == 1)), int(np.sum(y_tr_sub == 0)))
    if eff_splits < 2:
        local_splits = [(np.arange(len(y_tr_sub) // 2), np.arange(len(y_tr_sub) // 2, len(y_tr_sub)))]
    else:
        try:
            sgkf = StratifiedGroupKFold(n_splits=eff_splits, shuffle=True, random_state=seed + fold_seed_offset)
            local_splits = [(tr, va) for tr, va in sgkf.split(np.zeros((len(y_tr_sub), 1)), y_tr_sub, groups=pids_tr_sub)]
        except Exception:
            skf = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=seed + fold_seed_offset)
            local_splits = [(tr, va) for tr, va in skf.split(np.zeros((len(y_tr_sub), 1)), y_tr_sub)]

    best_params: dict[str, Any] = {}
    best_ap = -1.0
    for params in wp02_config["search"][model]:
        scores: list[float] = []
        for s_tr, s_va in local_splits:
            g_tr, g_va = tr_idx[s_tr], tr_idx[s_va]
            pipe = _fit_pipeline_with_overrides(
                model,
                recs_allowed,
                df.iloc[g_tr][allowed_features],
                y[g_tr],
                seed,
                params,
                imbalance,
                missing_strategy=missing_strategy,
                add_missing_indicators=add_missing_indicators,
            )
            p_va = pipe.predict_proba(df.iloc[g_va][allowed_features])[:, 1]
            if len(np.unique(y[g_va])) == 2:
                scores.append(float(wp02_metrics(y[g_va], p_va)["average_precision"]))
            else:
                scores.append(float(np.mean(y[g_va])))
        m_ap = float(np.mean(scores))
        if m_ap > best_ap:
            best_ap = m_ap
            best_params = dict(params)

    pipe_final = _fit_pipeline_with_overrides(
        model,
        recs_allowed,
        df.iloc[tr_idx][allowed_features],
        y[tr_idx],
        seed,
        best_params,
        imbalance,
        missing_strategy=missing_strategy,
        add_missing_indicators=add_missing_indicators,
    )
    return pipe_final.predict_proba(df.iloc[va_idx][allowed_features])[:, 1], list(allowed_features)


def _compute_sanitized_missing_matrix(
    df: pd.DataFrame,
    records: list[Any],
    fs_b_cols: list[str],
) -> pd.DataFrame:
    num_cols = [r.feature_name for r in records if r.feature_name in set(fs_b_cols) and r.clinical_data_type in _NUMERIC_TYPES]
    guard = ClinicalSchemaGuardTransformer(
        feature_names=fs_b_cols,
        numeric_features=num_cols,
        provisional_tokens=DEFAULT_PROVISIONAL_TOKENS,
    )
    sanitized = guard.fit_transform(df[fs_b_cols])
    return sanitized.isna()


def _format_privacy_eval(
    eval_res: dict[str, Any],
    *,
    min_cell: int,
    min_n_rel: int,
    min_ev_rel: int,
) -> tuple[dict[str, Any], str, str]:
    n = eval_res["n"]
    ev = eval_res["events"]
    non_ev = n - ev
    out = dict(eval_res)
    if (0 < n < min_cell) or (0 < ev < min_cell) or (0 < non_ev < min_cell):
        out["n_display"] = "<5_SUPPRESSED" if 0 < n < min_cell else str(n)
        out["events_display"] = "<5_SUPPRESSED" if 0 < ev < min_cell else str(ev)
        out["n"] = None
        out["events"] = None
        for k in (
            "prevalence_baseline",
            "average_precision",
            "ap_ci_95_lower",
            "ap_ci_95_upper",
            "ap_lift_over_prevalence",
            "auroc",
            "auroc_ci_95_lower",
            "auroc_ci_95_upper",
            "brier",
            "brier_ci_95_lower",
            "brier_ci_95_upper",
            "brier_oof_prev_baseline",
            "brier_skill_score_oof",
            "log_loss",
            "log_loss_ci_95_lower",
            "log_loss_ci_95_upper",
            "calibration_intercept",
            "calibration_slope",
        ):
            out[k] = np.nan
        return out, "SUPPRESSED_SMALL_CELL_PRIVACY", "SUPPRESSED_SMALL_CELL_PRIVACY"

    out["n_display"] = str(n)
    out["events_display"] = str(ev)
    if eval_res.get("status") == "SINGLE_CLASS_UNDEFINED_DISCRIMINATION":
        return out, "SINGLE_CLASS_UNDEFINED", "UNDERPOWERED_SINGLE_CLASS"
    if n < min_n_rel or ev < min_ev_rel:
        return out, "AVAILABLE_SPARSE_CAUTION", "UNDERPOWERED_SPARSE_EVENTS_DO_NOT_INTERPRET_SUPERIORITY"
    return out, "AVAILABLE", "ADEQUATE_EXPLORATORY_SUBGROUP"


def _extract_lr_missing_indicator_share(
    wp01_bundle: dict[str, Any],
    wp02_bundle: dict[str, Any],
    wp03_bundle: dict[str, Any],
    cand_id: str,
) -> dict[str, Any]:
    """Quantify standardized logistic regression coefficient mass placed on __ismissing flags across folds."""
    import joblib

    entry = next(c for c in wp03_bundle["candidate_registry"]["candidates"] if c["candidate_id"] == cand_id)
    fold_paths = entry["artifact_locations"]["fold_model_paths"]
    wp02_dir: Path = wp02_bundle["wp02_dir"]
    wp03_dir: Path = wp03_bundle["wp03_dir"]
    shares: list[float] = []
    n_ind_list: list[int] = []
    n_tot_list: list[int] = []

    for fp in fold_paths:
        p = Path(fp)
        if not p.is_file():
            marker = "reconstructed_candidates" if entry["artifact_locations"].get("reconstructed") else "checkpoints"
            base = wp03_dir if marker == "reconstructed_candidates" else wp02_dir
            parts = p.parts
            if marker in parts:
                idx = len(parts) - 1 - parts[::-1].index(marker)
                p = safe_child(base, Path(*parts[idx:]))
        if not p.is_file():
            continue
        pipe = joblib.load(p)
        pre = pipe.named_steps["preprocessor"]
        est = pipe.named_steps["model"]
        names = list(pre.get_feature_names_out())
        coefs = np.abs(est.coef_[0])
        ind_mask = np.array([n.endswith("__ismissing") for n in names], dtype=bool)
        tot = float(np.sum(coefs))
        ind_sum = float(np.sum(coefs[ind_mask])) if ind_mask.any() else 0.0
        shares.append(ind_sum / tot if tot > 0 else 0.0)
        n_ind_list.append(int(ind_mask.sum()))
        n_tot_list.append(int(len(names)))

    return {
        "candidate_id": cand_id,
        "folds_inspected": len(shares),
        "mean_missing_indicator_count": float(np.mean(n_ind_list)) if n_ind_list else np.nan,
        "mean_total_encoded_features": float(np.mean(n_tot_list)) if n_tot_list else np.nan,
        "mean_abs_coef_share_missing_indicators": float(np.mean(shares)) if shares else np.nan,
    }


def _define_clinical_subgroups(
    dev_df: pd.DataFrame,
    fs_b_cols: list[str],
) -> list[tuple[str, str, pd.Series]]:
    """Build baseline documented subgroup masks strictly from cohort_A_development.csv."""
    subgroups: list[tuple[str, str, pd.Series]] = []

    if "age" in fs_b_cols and "age" in dev_df.columns:
        age_vals = pd.to_numeric(dev_df["age"], errors="coerce")
        subgroups.append(("Age", "<65_years", age_vals < 65))
        subgroups.append(("Age", "65_to_79_years", (age_vals >= 65) & (age_vals < 80)))
        subgroups.append(("Age", ">=80_years", age_vals >= 80))

    if "gender" in fs_b_cols and "gender" in dev_df.columns:
        g_raw = dev_df["gender"].astype(str).str.strip().str.lower()
        male_mask = g_raw.isin(["male", "m", "1", "1.0"])
        female_mask = g_raw.isin(["female", "f", "0", "0.0"])
        if male_mask.any():
            subgroups.append(("Sex", "Male", male_mask))
        if female_mask.any():
            subgroups.append(("Sex", "Female", female_mask))

    if "NYHA.cardiac.function.classification" in fs_b_cols and "NYHA.cardiac.function.classification" in dev_df.columns:
        nyha = dev_df["NYHA.cardiac.function.classification"].astype(str).str.strip().str.upper()
        subgroups.append(("NYHA_Class", "I_or_II", nyha.isin(["I", "II", "1", "2"])))
        subgroups.append(("NYHA_Class", "III", nyha.isin(["III", "3"])))
        subgroups.append(("NYHA_Class", "IV", nyha.isin(["IV", "4"])))

    if "Killip.grade" in fs_b_cols and "Killip.grade" in dev_df.columns:
        kil = dev_df["Killip.grade"].astype(str).str.strip().str.upper()
        subgroups.append(("Killip_Grade", "I", kil.isin(["I", "1"])))
        subgroups.append(("Killip_Grade", "II", kil.isin(["II", "2"])))
        subgroups.append(("Killip_Grade", "III_or_IV", kil.isin(["III", "IV", "3", "4"])))

    if "CCI.score" in fs_b_cols and "CCI.score" in dev_df.columns:
        cci = pd.to_numeric(dev_df["CCI.score"], errors="coerce")
        subgroups.append(("CCI_Score", "<=1", cci <= 1))
        subgroups.append(("CCI_Score", "2", cci == 2))
        subgroups.append(("CCI_Score", ">=3", cci >= 3))

    return subgroups


def run_e16_robustness(
    wp01_bundle: dict[str, Any],
    wp02_bundle: dict[str, Any],
    wp03_bundle: dict[str, Any],
    e14_result: dict[str, Any],
    config: dict[str, Any],
    output_dir: Path,
    mode: str,
    run_hash: str,
    resume: bool,
    *,
    timing_approval_doc: dict[str, Any] | None = None,
    execute_timing_safe_sensitivity: bool = False,
) -> dict[str, Any]:
    """Run Experiment E16: cohort, missingness, timing-safe, and subgroup robustness analyses."""
    data_src = data_source_label(mode)
    boot_cfg = config["bootstrap"]
    n_rep = int(boot_cfg["n_replicates"])
    seed = int(boot_cfg["seed"])
    conf_level = float(boot_cfg["confidence_level"])
    eps_ll = float(config["calibration"]["log_loss_eps"])
    wp02_config = wp02_bundle["provenance"]["config"]
    cal_cfg = wp03_bundle["provenance"]["config"]["calibration"]
    ordered_ids = [c["candidate_id"] for c in config["preserved_candidates"]]
    refit_ids = list(config.get("refit_candidates", ["C01", "C02", "C03"]))
    cand_by_id = {c["candidate_id"]: c for c in config["preserved_candidates"]}
    records = wp01_bundle["records"]
    fs_b_cols = list(wp01_bundle["gate"]["approved_fs_b"])
    pid_col = wp01_bundle["pid_col"]
    fold_registry = wp01_bundle["fold_registry"]
    sens_splits = wp01_bundle["sensitivity_splits"]
    oof_preds = wp03_bundle["oof_predictions"]
    wp03_boot_indices = wp03_bundle["boot_indices"]

    rob_dir = output_dir / "robustness"
    ckpt_dir = rob_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 6.1 Cohort Sensitivity (T18): Restricted Eval vs Fold-Local Refit
    # ------------------------------------------------------------------
    t18_rows: list[dict[str, Any]] = []
    cohort_refit_store: dict[str, dict[str, pd.DataFrame]] = {}

    for c_key in ["cohort_A"] + list(config["sensitivity_cohorts"]):
        s_info = sens_splits[c_key]
        c_pids = s_info["patient_set"]
        c_df = s_info["dev_df"]
        c_y = s_info["y"]

        # Regime A: Restricted evaluation of existing Cohort A OOF predictions (C01-C04)
        for cid in ordered_ids:
            for state in ("uncalibrated", "nested_sigmoid"):
                base_odf = oof_preds[cid][state]
                sub_odf = base_odf[base_odf["patient_id"].isin(c_pids)].reset_index(drop=True)
                if len(sub_odf) != len(c_df):
                    raise GovernanceError(f"Aligned restricted OOF count mismatch on {c_key} for {cid}")
                ev_res = evaluate_binary_predictions(
                    sub_odf["y"].to_numpy(dtype=int),
                    sub_odf["p"].to_numpy(dtype=float),
                    sub_odf["fold"].to_numpy(dtype=int),
                    seed=seed + 101,
                    n_replicates=n_rep,
                    confidence_level=conf_level,
                    eps_ll=eps_ll,
                    boot_indices=wp03_boot_indices if c_key == "cohort_A" else None,
                )
                t18_rows.append(
                    {
                        "cohort_key": c_key,
                        "evaluation_regime": (
                            "primary_cohort_a_wp03_cached"
                            if c_key == "cohort_A"
                            else "restricted_evaluation_existing_oof"
                        ),
                        "candidate_id": cid,
                        "wp02_experiment_id": cand_by_id[cid]["wp02_experiment_id"],
                        "calibration_state": state,
                        **ev_res,
                    }
                )

        # Regime B: Cohort-specific fold-local refit (C01, C02, C03 on non-A cohorts)
        if c_key != "cohort_A":
            cohort_refit_store[c_key] = {}
            restricted_reg = restrict_fold_registry_to_cohort(fold_registry, c_pids)
            for cid in refit_ids:
                c_ckpt = ckpt_dir / f"cohort_refit_{c_key}_{cid}.csv"
                c_meta = ckpt_dir / f"cohort_refit_{c_key}_{cid}.json"
                if c_ckpt.exists() and c_meta.exists():
                    if not resume:
                        raise CheckpointError(
                            f"Existing E16 checkpoint {c_ckpt.name} requires --resume or a clean output directory"
                        )
                    meta = read_json(c_meta)
                    if meta.get("run_hash") != run_hash or compute_file_sha256(c_ckpt) != meta.get("csv_sha256"):
                        raise CheckpointError(f"E16 cohort checkpoint mismatch for {c_key}/{cid}")
                    refit_df = pd.read_csv(c_ckpt, dtype={"patient_id": str}, keep_default_na=False)
                    refit_df["patient_id"] = refit_df["patient_id"].str.strip()
                else:
                    refit_df = run_fold_local_refit_with_nested_sigmoid(
                        cand_by_id[cid],
                        c_df,
                        c_y,
                        pid_col,
                        records,
                        fs_b_cols,
                        restricted_reg,
                        wp02_config,
                        cal_cfg,
                    )
                    write_csv_atomic(refit_df, c_ckpt)
                    write_json(
                        c_meta,
                        {"run_hash": run_hash, "csv_sha256": compute_file_sha256(c_ckpt)},
                    )
                cohort_refit_store[c_key][cid] = refit_df

                for state, p_col in (("uncalibrated", "p_uncalibrated"), ("nested_sigmoid", "p_nested_sigmoid")):
                    ev_res = evaluate_binary_predictions(
                        refit_df["y"].to_numpy(dtype=int),
                        refit_df[p_col].to_numpy(dtype=float),
                        refit_df["fold"].to_numpy(dtype=int),
                        seed=seed + 202,
                        n_replicates=n_rep,
                        confidence_level=conf_level,
                        eps_ll=eps_ll,
                    )
                    t18_rows.append(
                        {
                            "cohort_key": c_key,
                            "evaluation_regime": "cohort_specific_fold_local_refit",
                            "candidate_id": cid,
                            "wp02_experiment_id": cand_by_id[cid]["wp02_experiment_id"],
                            "calibration_state": state,
                            **ev_res,
                        }
                    )

    t18_df = add_table_metadata(
        pd.DataFrame(t18_rows),
        data_source=data_src,
        evaluation_scope="development_only_holdout_sealed",
        applicable_cohort=[r["cohort_key"] for r in t18_rows],
        candidate_configuration=[f"{r['candidate_id']}:{r['calibration_state']}:{r['evaluation_regime']}" for r in t18_rows],
        exploratory_status="exploratory_cohort_sensitivity_do_not_conflate_restricted_vs_refit",
        result_availability=[r["status"] for r in t18_rows],
        statistical_limitations=(
            "Average Precision baselines depend on cohort event prevalence; compare AP lift over prevalence alongside AP. "
            "Sensitivity cohorts condition on post-admission survival/disposition or Day>1 retention."
        ),
    )
    write_csv_atomic(t18_df, output_dir / "tables" / "T18_cohort_sensitivity_analysis.csv")

    # ------------------------------------------------------------------
    # 6.2 Missingness Sensitivity (T19)
    # ------------------------------------------------------------------
    dev_df = wp01_bundle["dev_df"]
    dev_y = wp01_bundle["y"]
    miss_mask_mat = _compute_sanitized_missing_matrix(dev_df, records, fs_b_cols)
    pred_miss_summary = pd.DataFrame(
        {
            "predictor": fs_b_cols,
            "n_dev": int(len(dev_df)),
            "n_missing_dev": [int(miss_mask_mat[c].sum()) for c in fs_b_cols],
            "pct_missing_dev": [round(float(miss_mask_mat[c].mean() * 100.0), 3) for c in fs_b_cols],
            "triggers_missing_indicator_5_to_95pct": [
                bool(0.05 <= float(miss_mask_mat[c].mean()) <= 0.95) for c in fs_b_cols
            ],
        }
    )
    write_csv_atomic(pred_miss_summary, rob_dir / "e16_missingness_predictor_summary.csv")

    patient_miss_frac = miss_mask_mat.mean(axis=1).to_numpy(dtype=float)
    miss_burden_summary = {
        "n_dev": int(len(dev_df)),
        "mean_patient_missing_frac": float(np.mean(patient_miss_frac)),
        "median_patient_missing_frac": float(np.median(patient_miss_frac)),
        "iqr_patient_missing_frac": [
            float(np.percentile(patient_miss_frac, 25)),
            float(np.percentile(patient_miss_frac, 75)),
        ],
        "mean_missing_frac_events": float(np.mean(patient_miss_frac[dev_y == 1])) if (dev_y == 1).any() else np.nan,
        "mean_missing_frac_nonevents": float(np.mean(patient_miss_frac[dev_y == 0])) if (dev_y == 0).any() else np.nan,
        "n_predictors_5_to_95pct_missing": int(pred_miss_summary["triggers_missing_indicator_5_to_95pct"].sum()),
        "n_predictors_all_missing_in_dev": int((pred_miss_summary["pct_missing_dev"] == 100.0).sum()),
    }

    lr_indicator_shares = {
        cid: _extract_lr_missing_indicator_share(wp01_bundle, wp02_bundle, wp03_bundle, cid)
        for cid in ("C01", "C03")
    }

    miss_corr_rows: list[dict[str, Any]] = []
    for cid in ordered_ids:
        for state in ("uncalibrated", "nested_sigmoid"):
            p_vec = oof_preds[cid][state]["p"].to_numpy(dtype=float)
            sq_err = (dev_y - p_vec) ** 2
            if float(np.std(patient_miss_frac)) > 1e-12 and float(np.std(sq_err)) > 1e-12:
                sp = float(spearmanr(patient_miss_frac, sq_err).statistic)
                pe = float(pearsonr(patient_miss_frac, sq_err).statistic)
            else:
                sp, pe = np.nan, np.nan
            miss_corr_rows.append(
                {
                    "candidate_id": cid,
                    "calibration_state": state,
                    "spearman_miss_vs_sq_error": sp if np.isfinite(sp) else None,
                    "pearson_miss_vs_sq_error": pe if np.isfinite(pe) else None,
                }
            )

    min_cell = int(config["subgroups"]["min_cell_count_privacy"])
    min_n_rel = int(config["subgroups"]["min_subgroup_n_reliable"])
    min_ev_rel = int(config["subgroups"]["min_subgroup_events_reliable"])
    bounds = config["missingness"]["patient_strata_bounds"]
    low_b, high_b = float(bounds[0]), float(bounds[1])
    strata_masks = [
        (f"missing_le_{int(low_b * 100)}pct", patient_miss_frac <= low_b),
        (f"missing_{int(low_b * 100)}_to_{int(high_b * 100)}pct", (patient_miss_frac > low_b) & (patient_miss_frac <= high_b)),
        (f"missing_gt_{int(high_b * 100)}pct", patient_miss_frac > high_b),
    ]

    t19_rows: list[dict[str, Any]] = []
    for s_label, mask in strata_masks:
        if not mask.any():
            continue
        for cid in ordered_ids:
            for state in ("uncalibrated", "nested_sigmoid"):
                odf = oof_preds[cid][state]
                raw_eval = evaluate_binary_predictions(
                    odf.loc[mask, "y"].to_numpy(dtype=int),
                    odf.loc[mask, "p"].to_numpy(dtype=float),
                    odf.loc[mask, "fold"].to_numpy(dtype=int),
                    seed=seed + 303,
                    n_replicates=n_rep,
                    confidence_level=conf_level,
                    eps_ll=eps_ll,
                )
                clean_eval, avail_lbl, rel_lbl = _format_privacy_eval(
                    raw_eval, min_cell=min_cell, min_n_rel=min_n_rel, min_ev_rel=min_ev_rel
                )
                t19_rows.append(
                    {
                        "analysis_type": "patient_missingness_stratum",
                        "stratum_or_imputation": s_label,
                        "candidate_id": cid,
                        "calibration_state": state,
                        "reliability_flag": rel_lbl,
                        "_avail": avail_lbl,
                        **clean_eval,
                    }
                )

    # Bounded fold-local imputation / missing-indicator sensitivity experiments
    imputation_experiments: list[tuple[str, str, dict[str, Any]]] = []
    if config["missingness"].get("run_no_indicator_sensitivity", True):
        imputation_experiments.append(("C01", "harmonized_median_no_indicators", {"missing_strategy": "harmonized_median", "add_missing_indicators": False}))
        imputation_experiments.append(("C03", "harmonized_median_no_indicators", {"missing_strategy": "harmonized_median", "add_missing_indicators": False}))
    if config["missingness"].get("run_xgboost_median_sensitivity", True):
        imputation_experiments.append(("C02", "harmonized_median_with_indicators", {"missing_strategy": "harmonized_median", "add_missing_indicators": True}))

    for cid, imp_label, imp_kw in imputation_experiments:
        i_ckpt = ckpt_dir / f"missingness_{cid}_{imp_label}.csv"
        i_meta = ckpt_dir / f"missingness_{cid}_{imp_label}.json"
        if i_ckpt.exists() and i_meta.exists():
            if not resume:
                raise CheckpointError(
                    f"Existing E16 missingness checkpoint {i_ckpt.name} requires --resume or a clean output directory"
                )
            meta = read_json(i_meta)
            if meta.get("run_hash") != run_hash or compute_file_sha256(i_ckpt) != meta.get("csv_sha256"):
                raise CheckpointError(f"E16 missingness checkpoint mismatch for {cid}/{imp_label}")
            imp_df = pd.read_csv(i_ckpt, dtype={"patient_id": str}, keep_default_na=False)
        else:
            imp_df = run_fold_local_refit_with_nested_sigmoid(
                cand_by_id[cid],
                dev_df,
                dev_y,
                pid_col,
                records,
                fs_b_cols,
                fold_registry,
                wp02_config,
                cal_cfg,
                missing_strategy=imp_kw["missing_strategy"],
                add_missing_indicators=imp_kw["add_missing_indicators"],
            )
            write_csv_atomic(imp_df, i_ckpt)
            write_json(i_meta, {"run_hash": run_hash, "csv_sha256": compute_file_sha256(i_ckpt)})

        for state, p_col in (("uncalibrated", "p_uncalibrated"), ("nested_sigmoid", "p_nested_sigmoid")):
            ev_res = evaluate_binary_predictions(
                imp_df["y"].to_numpy(dtype=int),
                imp_df[p_col].to_numpy(dtype=float),
                imp_df["fold"].to_numpy(dtype=int),
                seed=seed + 404,
                n_replicates=n_rep,
                confidence_level=conf_level,
                eps_ll=eps_ll,
                boot_indices=wp03_boot_indices,
            )
            t19_rows.append(
                {
                    "analysis_type": "fold_local_imputation_sensitivity",
                    "stratum_or_imputation": imp_label,
                    "candidate_id": cid,
                    "calibration_state": state,
                    "reliability_flag": "FOLD_LOCAL_IMPUTATION_COMPARISON",
                    "_avail": ev_res["status"],
                    "n_display": str(ev_res["n"]),
                    "events_display": str(ev_res["events"]),
                    **ev_res,
                }
            )

    t19_raw = pd.DataFrame(t19_rows)
    avail_t19 = t19_raw.pop("_avail").tolist()
    t19_df = add_table_metadata(
        t19_raw,
        data_source=data_src,
        evaluation_scope="development_only_cohort_A",
        applicable_cohort="cohort_A_development",
        candidate_configuration=[f"{r['candidate_id']}:{r['calibration_state']}:{r['stratum_or_imputation']}" for r in t19_rows],
        exploratory_status="exploratory_missingness_sensitivity",
        result_availability=avail_t19,
        statistical_limitations=(
            "Imputation and missingness indicators are fitted strictly inside training folds; "
            "patient strata with small counts (<5) are suppressed to protect privacy."
        ),
    )
    write_csv_atomic(t19_df, output_dir / "tables" / "T19_missingness_robustness_analysis.csv")

    miss_doc = {
        "experiment": "E16_missingness_robustness",
        "data_mode": mode,
        "patient_missingness_burden": miss_burden_summary,
        "lr_missing_indicator_coef_shares": lr_indicator_shares,
        "missingness_vs_squared_error": miss_corr_rows,
    }
    write_json(rob_dir / "e16_missingness_summary.json", miss_doc)

    # ------------------------------------------------------------------
    # 6.3 Timing-Safe Predictor Sensitivity (Conditional on Explicit Human Approval)
    # ------------------------------------------------------------------
    wp02_dir: Path = wp02_bundle["wp02_dir"]
    t01_path = wp02_dir / "T01_FS_A_baseline.csv"
    fs_a_ref_rows: list[dict[str, Any]] = []
    if t01_path.is_file():
        t01_df = pd.read_csv(t01_path)
        for _, r in t01_df.iterrows():
            fs_a_ref_rows.append(
                {
                    "experiment": r["experiment"],
                    "model": r["model"],
                    "n": int(r["n"]),
                    "events": int(r["events"]),
                    "average_precision": float(r["average_precision"]),
                    "auroc": float(r["auroc"]),
                    "brier": float(r["brier"]),
                }
            )

    timing_safe_status = "PENDING_HUMAN_TIMING_APPROVAL_NOT_EXECUTED"
    timing_safe_results: list[dict[str, Any]] = []
    if timing_approval_doc is not None and execute_timing_safe_sensitivity:
        approved_ts_cols = list(timing_approval_doc.get("approved_timing_safe_allowlist", []))
        if not approved_ts_cols or not set(approved_ts_cols).issubset(set(fs_b_cols)):
            raise GovernanceError("Invalid approved_timing_safe_allowlist in timing_approval_doc")
        ts_dir = rob_dir / "timing_safe_v1_1"
        ts_dir.mkdir(parents=True, exist_ok=True)
        for cid in refit_ids:
            ts_df = run_fold_local_refit_with_nested_sigmoid(
                cand_by_id[cid],
                dev_df,
                dev_y,
                pid_col,
                records,
                approved_ts_cols,
                fold_registry,
                wp02_config,
                cal_cfg,
            )
            for state, p_col in (("uncalibrated", "p_uncalibrated"), ("nested_sigmoid", "p_nested_sigmoid")):
                ev_res = evaluate_binary_predictions(
                    ts_df["y"].to_numpy(dtype=int),
                    ts_df[p_col].to_numpy(dtype=float),
                    ts_df["fold"].to_numpy(dtype=int),
                    seed=seed + 505,
                    n_replicates=n_rep,
                    confidence_level=conf_level,
                    eps_ll=eps_ll,
                    boot_indices=wp03_boot_indices,
                )
                timing_safe_results.append(
                    {
                        "protocol_version": "v1.1-timing-safe",
                        "predictor_count": len(approved_ts_cols),
                        "candidate_id": cid,
                        "calibration_state": state,
                        **ev_res,
                    }
                )
        write_json(ts_dir / "timing_safe_results.json", {"results": timing_safe_results})
        timing_safe_status = "EXECUTED_SEPARATE_PROTOCOL_V1_1_TIMING_SAFE"

    timing_sens_doc = {
        "experiment": "E16_timing_safe_predictor_sensitivity",
        "data_mode": mode,
        "status": timing_safe_status,
        "v1_0_fs_b_count": len(fs_b_cols),
        "v1_0_fs_a_count": len(wp01_bundle["gate"]["approved_fs_a"]),
        "proposed_v1_1_timing_safe_count": e14_result["timing_safe_spec"]["proposed_timing_safe_count"],
        "excluded_uncertain_predictors": e14_result["timing_safe_spec"]["excluded_or_held_for_timing_uncertainty"],
        "existing_wp02_fs_a_baseline_reference": fs_a_ref_rows,
        "v1_1_timing_safe_results": timing_safe_results,
        "note": "Protocol v1.0 tables remain untouched; revised predictor sensitivity requires explicit human approval.",
    }
    write_json(rob_dir / "e16_timing_safe_sensitivity.json", timing_sens_doc)

    # ------------------------------------------------------------------
    # 6.4 Subgroup Robustness (T20) with Small-Cell Privacy Masking
    # ------------------------------------------------------------------
    subgroups = _define_clinical_subgroups(dev_df, fs_b_cols)
    t20_rows: list[dict[str, Any]] = []
    for grp_name, level_name, mask in subgroups:
        mask_arr = mask.to_numpy(dtype=bool)
        if not mask_arr.any():
            continue
        for cid in ordered_ids:
            for state in ("uncalibrated", "nested_sigmoid"):
                odf = oof_preds[cid][state]
                raw_eval = evaluate_binary_predictions(
                    odf.loc[mask_arr, "y"].to_numpy(dtype=int),
                    odf.loc[mask_arr, "p"].to_numpy(dtype=float),
                    odf.loc[mask_arr, "fold"].to_numpy(dtype=int),
                    seed=seed + 606,
                    n_replicates=n_rep,
                    confidence_level=conf_level,
                    eps_ll=eps_ll,
                )
                clean_eval, avail_lbl, rel_lbl = _format_privacy_eval(
                    raw_eval, min_cell=min_cell, min_n_rel=min_n_rel, min_ev_rel=min_ev_rel
                )
                t20_rows.append(
                    {
                        "subgroup_variable": grp_name,
                        "subgroup_level": level_name,
                        "candidate_id": cid,
                        "calibration_state": state,
                        "reliability_flag": rel_lbl,
                        "_avail": avail_lbl,
                        **clean_eval,
                    }
                )

    t20_raw = pd.DataFrame(t20_rows)
    avail_t20 = t20_raw.pop("_avail").tolist() if len(t20_raw) else []
    t20_df = add_table_metadata(
        t20_raw,
        data_source=data_src,
        evaluation_scope="development_only_cohort_A_subgroup_OOF",
        applicable_cohort="cohort_A_development",
        candidate_configuration=[f"{r['candidate_id']}:{r['calibration_state']}:{r['subgroup_variable']}={r['subgroup_level']}" for r in t20_rows],
        exploratory_status="exploratory_subgroup_robustness_no_fairness_claim",
        result_availability=avail_t20,
        statistical_limitations=(
            f"Minimum reliability threshold: n>={min_n_rel} and events>={min_ev_rel}; "
            f"cells with 0 < count < {min_cell} are suppressed. Sparse-event subgroups carry wide uncertainty "
            "and must not be used to claim subgroup superiority or fairness."
        ),
    )
    write_csv_atomic(t20_df, output_dir / "tables" / "T20_subgroup_performance_and_uncertainty.csv")

    summary_doc = {
        "experiment": "E16_development_robustness_and_sensitivity",
        "data_mode": mode,
        "cohort_sensitivity_rows": len(t18_df),
        "missingness_sensitivity_rows": len(t19_df),
        "subgroup_rows": len(t20_df),
        "timing_safe_sensitivity_status": timing_safe_status,
        "patient_missingness_burden": miss_burden_summary,
        "lr_missing_indicator_coef_shares": lr_indicator_shares,
    }
    write_json(rob_dir / "e16_robustness_summary.json", summary_doc)

    return {
        "summary": summary_doc,
        "t18_df": t18_df,
        "t19_df": t19_df,
        "t20_df": t20_df,
        "cohort_refits": cohort_refit_store,
        "missingness_doc": miss_doc,
        "timing_sensitivity": timing_sens_doc,
    }
