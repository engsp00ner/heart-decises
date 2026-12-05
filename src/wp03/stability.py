"""Experiment E12: Reduced-feature (C03 L1 Top-30) selection stability and sensitivity."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from dataset_inspection.config import compute_file_sha256
from experiments.core import rank_features
from wp03.io_utils import CheckpointError, read_json, write_csv_atomic, write_json


def compute_pairwise_stability(
    rankings: list[list[str]], feature_universe: list[str], k: int
) -> list[dict[str, float]]:
    """Compute pairwise Top-K overlap, Jaccard similarity, and Spearman rank correlation."""
    eff_k = min(int(k), len(feature_universe))
    pairs_out: list[dict[str, float]] = []
    pos_maps = [{feat: idx + 1 for idx, feat in enumerate(r)} for r in rankings]
    for (r_a, pos_a), (r_b, pos_b) in itertools.combinations(zip(rankings, pos_maps), 2):
        set_a = set(r_a[:eff_k])
        set_b = set(r_b[:eff_k])
        inter = len(set_a & set_b)
        union = len(set_a | set_b)
        overlap = float(inter / eff_k) if eff_k > 0 else np.nan
        jaccard = float(inter / union) if union > 0 else np.nan
        vec_a = [pos_a[f] for f in feature_universe]
        vec_b = [pos_b[f] for f in feature_universe]
        rho = float(spearmanr(vec_a, vec_b).statistic)
        pairs_out.append(
            {
                "top_k_overlap": overlap,
                "jaccard_similarity": jaccard,
                "spearman": rho if np.isfinite(rho) else 0.0,
            }
        )
    return pairs_out


def _summarize_fold_rankings(
    ranking_rows: list[dict[str, Any]],
    pairwise_rows: list[dict[str, float]],
    feature_universe: list[str],
    feature_metadata: dict[str, dict[str, Any]],
    k: int,
    label: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw_df = pd.DataFrame(ranking_rows)
    grouped = (
        raw_df.groupby("feature", as_index=False)
        .agg(
            mean_rank=("rank", "mean"),
            rank_sd=("rank", "std"),
            importance_mean=("importance", "mean"),
            importance_sd=("importance", "std"),
            selection_frequency_top_k=("selected_top_k", "mean"),
            nonzero_frequency=("is_nonzero", "mean"),
            times_selected=("selected_top_k", "sum"),
            n_folds=("rank", "count"),
        )
        .sort_values(["selection_frequency_top_k", "mean_rank", "feature"], ascending=[False, True, True])
        .reset_index(drop=True)
    )
    grouped["rank_sd"] = grouped["rank_sd"].fillna(0.0)
    grouped["importance_sd"] = grouped["importance_sd"].fillna(0.0)
    grouped["stability_regime"] = label
    grouped["clinical_category"] = [feature_metadata.get(f, {}).get("clinical_category", "") for f in grouped["feature"]]
    grouped["clinical_data_type"] = [feature_metadata.get(f, {}).get("clinical_data_type", "") for f in grouped["feature"]]
    grouped["redundancy_group"] = [feature_metadata.get(f, {}).get("redundancy_group", "NONE") for f in grouped["feature"]]
    grouped["redundancy_note"] = [feature_metadata.get(f, {}).get("redundancy_note", "") for f in grouped["feature"]]
    grouped["in_fs_a"] = [feature_metadata.get(f, {}).get("in_fs_a", False) for f in grouped["feature"]]
    grouped["correlated_group_member"] = grouped["redundancy_group"] != "NONE"
    grouped["unstable_selection_flag"] = grouped["selection_frequency_top_k"].between(0.2, 0.8)

    pw_df = pd.DataFrame(pairwise_rows)
    agg_summary = {
        "regime": label,
        "k": int(min(k, len(feature_universe))),
        "n_partitions": int(raw_df[["repeat", "fold"]].drop_duplicates().shape[0]) if "repeat" in raw_df else int(raw_df["fold"].nunique()),
        "mean_top_k_overlap": float(pw_df["top_k_overlap"].mean()) if len(pw_df) else np.nan,
        "sd_top_k_overlap": float(pw_df["top_k_overlap"].std(ddof=1)) if len(pw_df) > 1 else 0.0,
        "mean_jaccard": float(pw_df["jaccard_similarity"].mean()) if len(pw_df) else np.nan,
        "sd_jaccard": float(pw_df["jaccard_similarity"].std(ddof=1)) if len(pw_df) > 1 else 0.0,
        "mean_spearman": float(pw_df["spearman"].mean()) if len(pw_df) else np.nan,
        "sd_spearman": float(pw_df["spearman"].std(ddof=1)) if len(pw_df) > 1 else 0.0,
        "always_selected_count": int((grouped["selection_frequency_top_k"] == 1.0).sum()),
        "unstable_20_to_80_count": int(grouped["unstable_selection_flag"].sum()),
    }
    return grouped, agg_summary


def _extract_rankings_from_wp02_details(
    details: list[dict[str, Any]], fs_b_names: list[str], k: int
) -> tuple[list[list[str]], list[dict[str, Any]]]:
    eff_k = min(int(k), len(fs_b_names))
    rankings: list[list[str]] = []
    rows: list[dict[str, Any]] = []
    for d in details:
        fid = int(d["fold"])
        scores = {f: float(d.get("importance", {}).get(f, 0.0)) for f in fs_b_names}
        rank = sorted(fs_b_names, key=lambda f: (-scores[f], f))
        rankings.append(rank)
        selected_set = set(d.get("selected", rank[:eff_k]))
        for pos, feat in enumerate(rank, start=1):
            rows.append(
                {
                    "repeat": "primary",
                    "fold": fid,
                    "feature": feat,
                    "rank": pos,
                    "importance": scores[feat],
                    "selected_top_k": int(feat in selected_set),
                    "is_nonzero": int(scores[feat] > 0.0),
                }
            )
    return rankings, rows


def run_e12_feature_stability(
    wp01_bundle: dict[str, Any],
    wp02_bundle: dict[str, Any],
    candidate_artifacts: dict[str, dict[str, Any]],
    config: dict[str, Any],
    output_dir: Path,
    mode: str,
    run_hash: str,
    resume: bool,
) -> dict[str, Any]:
    """Run Experiment E12 stability analysis for C03 L1 Top-30 and compare MI/L1/SHAP artifacts."""
    stab_cfg = config["feature_stability"]
    top_k = int(stab_cfg["top_k"])
    fs_b_names = wp01_bundle["gate"]["approved_fs_b"]
    eff_k = min(top_k, len(fs_b_names))
    feature_meta = wp01_bundle["feature_metadata"]
    wp02_dir: Path = wp02_bundle["wp02_dir"]
    tracked_wp02: dict[str, str] = wp02_bundle["tracked_hashes"]
    fold_registry = wp01_bundle["fold_registry"]

    # 1. Primary 5-fold L1 Top-30 directly from verified C03 details.json (zero retraining).
    c03_details = candidate_artifacts["C03"]["details"]
    l1_prim_rankings, l1_prim_rows = _extract_rankings_from_wp02_details(c03_details, fs_b_names, top_k)
    l1_prim_pw = compute_pairwise_stability(l1_prim_rankings, fs_b_names, top_k)
    l1_prim_summary, l1_prim_agg = _summarize_fold_rankings(
        l1_prim_rows, l1_prim_pw, fs_b_names, feature_meta, top_k, "l1_primary_5fold"
    )
    write_csv_atomic(pd.DataFrame(l1_prim_rows), output_dir / "feature_stability" / "e12_l1_primary_fold_rankings.csv")

    # 2. Repeated 5x5-fold training-only L1 Top-30 stability (checkpointed for resume).
    rep_csv = output_dir / "feature_stability" / "e12_l1_repeated_rankings.csv"
    rep_ckpt = output_dir / "feature_stability" / "e12_l1_repeated_checkpoint.json"
    rep_rows: list[dict[str, Any]] = []
    rep_rankings: list[list[str]] = []

    if rep_ckpt.exists() and rep_csv.exists():
        if not resume:
            raise CheckpointError("Existing E12 repeated L1 checkpoint requires --resume or a clean output directory")
        meta = read_json(rep_ckpt)
        if meta.get("run_hash") != run_hash or compute_file_sha256(rep_csv) != meta.get("csv_sha256"):
            raise CheckpointError("E12 repeated L1 checkpoint provenance or hash mismatch")
        rep_df = pd.read_csv(rep_csv)
        rep_rows = rep_df.to_dict(orient="records")
        for (_, _), grp in rep_df.sort_values(["repeat", "fold", "rank"]).groupby(["repeat", "fold"], sort=False):
            rep_rankings.append(grp["feature"].tolist())
    elif stab_cfg.get("run_repeated_l1_stability", True):
        df_all = wp01_bundle["dev_df"]
        y_all = wp01_bundle["y"]
        pid_col = wp01_bundle["pid_col"]
        lookup = {p: i for i, p in enumerate(df_all[pid_col].astype(str).str.strip())}
        records = wp01_bundle["records"]
        seed = int(fold_registry["random_seed"])
        shap_limit = int(wp02_bundle["provenance"]["config"]["shap_sample_size"])
        for rep_name, folds in fold_registry["repeated_outer_cv"].items():
            for fold in folds:
                fid = int(fold["fold_id"])
                tr_idx = np.array([lookup[str(p).strip()] for p in fold["train_patient_ids"]], dtype=int)
                rank, scores = rank_features(
                    "l1",
                    "logistic_regression",
                    records,
                    df_all.iloc[tr_idx][fs_b_names],
                    y_all[tr_idx],
                    seed,
                    shap_limit,
                )
                rep_rankings.append(rank)
                top_set = set(rank[:eff_k])
                for pos, feat in enumerate(rank, start=1):
                    rep_rows.append(
                        {
                            "repeat": rep_name,
                            "fold": fid,
                            "feature": feat,
                            "rank": pos,
                            "importance": float(scores[feat]),
                            "selected_top_k": int(feat in top_set),
                            "is_nonzero": int(scores[feat] > 0.0),
                        }
                    )
        rep_df = pd.DataFrame(rep_rows)
        write_csv_atomic(rep_df, rep_csv)
        write_json(rep_ckpt, {"run_hash": run_hash, "csv_sha256": compute_file_sha256(rep_csv)})

    if rep_rows:
        l1_rep_pw = compute_pairwise_stability(rep_rankings, fs_b_names, top_k)
        l1_rep_summary, l1_rep_agg = _summarize_fold_rankings(
            rep_rows, l1_rep_pw, fs_b_names, feature_meta, top_k, "l1_repeated_5x5fold"
        )
    else:
        l1_rep_summary = l1_prim_summary.copy()
        l1_rep_summary["stability_regime"] = "l1_repeated_skipped"
        l1_rep_agg = {"regime": "l1_repeated_skipped", "n_partitions": 0}

    # 3. Compare existing WP02 MI and SHAP stability artifacts (gracefully tolerate missing SHAP!).
    method_summaries: list[dict[str, Any]] = [l1_prim_agg]
    if rep_rows:
        method_summaries.append(l1_rep_agg)

    mi_path = wp02_dir / "checkpoints" / "E04_logistic_regression_mi_30" / "details.json"
    if mi_path.is_file():
        tracked_wp02[str(mi_path.resolve())] = compute_file_sha256(mi_path)
        mi_details = read_json(mi_path)
        mi_rank, mi_rows = _extract_rankings_from_wp02_details(mi_details, fs_b_names, top_k)
        mi_pw = compute_pairwise_stability(mi_rank, fs_b_names, top_k)
        _, mi_agg = _summarize_fold_rankings(mi_rows, mi_pw, fs_b_names, feature_meta, top_k, "mi_primary_5fold")
        mi_agg["status"] = "AVAILABLE"
        method_summaries.append(mi_agg)
    else:
        method_summaries.append({"regime": "mi_primary_5fold", "status": "UNAVAILABLE_MISSING_ARTIFACT"})

    shap_30_path = wp02_dir / "checkpoints" / "E04_logistic_regression_shap_30" / "details.json"
    t05_path = wp02_dir / "T05_feature_stability.csv"
    pw_path = wp02_dir / "stability_pairwise_descriptive.csv"
    shap_rank_path = wp02_dir / "shap_ranking_logistic_regression.csv"

    shap_5fold_available = shap_30_path.is_file()
    shap_repeated_available = t05_path.is_file() and pw_path.is_file()
    shap_artifacts_available = shap_5fold_available and shap_repeated_available

    shap_freq_map: dict[str, float] = {}
    shap_rank_map: dict[str, float] = {}

    if shap_5fold_available:
        tracked_wp02[str(shap_30_path.resolve())] = compute_file_sha256(shap_30_path)
        sh_details = read_json(shap_30_path)
        sh_rank, sh_rows = _extract_rankings_from_wp02_details(sh_details, fs_b_names, top_k)
        sh_pw = compute_pairwise_stability(sh_rank, fs_b_names, top_k)
        _, sh_agg = _summarize_fold_rankings(sh_rows, sh_pw, fs_b_names, feature_meta, top_k, "shap_primary_5fold")
        sh_agg["status"] = "AVAILABLE"
        method_summaries.append(sh_agg)
    else:
        method_summaries.append({"regime": "shap_primary_5fold", "status": "UNAVAILABLE_MISSING_SHAP_ARTIFACT"})

    if shap_repeated_available:
        tracked_wp02[str(t05_path.resolve())] = compute_file_sha256(t05_path)
        tracked_wp02[str(pw_path.resolve())] = compute_file_sha256(pw_path)
        t05 = pd.read_csv(t05_path)
        t05_lr = t05[t05["model"] == "logistic_regression"].copy()
        pw = pd.read_csv(pw_path)
        pw_lr = pw[(pw["model"] == "logistic_regression") & (pw["k"] == min(top_k, 30))]
        if len(pw_lr) == 0:
            pw_lr = pw[(pw["model"] == "logistic_regression") & (pw["k"] == 30)]
        col_top = f"selection_frequency_top_{top_k}" if f"selection_frequency_top_{top_k}" in t05_lr else "selection_frequency_top_30"
        if col_top in t05_lr:
            shap_freq_map = dict(zip(t05_lr["feature"], t05_lr[col_top]))
        shap_rank_map = dict(zip(t05_lr["feature"], t05_lr["mean_rank"]))
        method_summaries.append(
            {
                "regime": "shap_repeated_5x5fold",
                "status": "AVAILABLE",
                "k": int(eff_k),
                "n_partitions": int(len(fold_registry["repeated_outer_cv"]) * len(fold_registry["primary_outer_cv"])),
                "mean_top_k_overlap": float(pw_lr["top_k_overlap"].mean()) if len(pw_lr) else np.nan,
                "sd_top_k_overlap": float(pw_lr["top_k_overlap"].std(ddof=1)) if len(pw_lr) > 1 else 0.0,
                "mean_jaccard": np.nan,
                "mean_spearman": float(pw_lr["spearman"].mean()) if len(pw_lr) else np.nan,
                "sd_spearman": float(pw_lr["spearman"].std(ddof=1)) if len(pw_lr) > 1 else 0.0,
                "always_selected_count": int((t05_lr[col_top] == 1.0).sum()) if col_top in t05_lr else None,
                "unstable_20_to_80_count": int(t05_lr["unstable_top10"].sum()) if "unstable_top10" in t05_lr else None,
            }
        )
    else:
        method_summaries.append({"regime": "shap_repeated_5x5fold", "status": "UNAVAILABLE_MISSING_SHAP_ARTIFACT"})

    if shap_rank_path.is_file():
        tracked_wp02[str(shap_rank_path.resolve())] = compute_file_sha256(shap_rank_path)

    write_csv_atomic(pd.DataFrame(method_summaries), output_dir / "feature_stability" / "e12_method_stability_summary.csv")

    # Merge primary L1, repeated L1, and optional SHAP summary per predictor for T13.
    rep_lookup = l1_rep_summary.set_index("feature")
    per_feature = l1_prim_summary.copy()
    per_feature["repeated_l1_selection_freq"] = [
        float(rep_lookup.loc[f, "selection_frequency_top_k"]) if f in rep_lookup.index else np.nan
        for f in per_feature["feature"]
    ]
    per_feature["repeated_l1_nonzero_freq"] = [
        float(rep_lookup.loc[f, "nonzero_frequency"]) if f in rep_lookup.index else np.nan
        for f in per_feature["feature"]
    ]
    per_feature["repeated_l1_mean_rank"] = [
        float(rep_lookup.loc[f, "mean_rank"]) if f in rep_lookup.index else np.nan
        for f in per_feature["feature"]
    ]
    per_feature["repeated_l1_rank_sd"] = [
        float(rep_lookup.loc[f, "rank_sd"]) if f in rep_lookup.index else np.nan
        for f in per_feature["feature"]
    ]
    per_feature["shap_repeated_selection_freq"] = [
        float(shap_freq_map[f]) if f in shap_freq_map else np.nan for f in per_feature["feature"]
    ]
    per_feature["shap_repeated_mean_rank"] = [
        float(shap_rank_map[f]) if f in shap_rank_map else np.nan for f in per_feature["feature"]
    ]
    per_feature["shap_artifact_status"] = "AVAILABLE" if shap_repeated_available else "UNAVAILABLE_MISSING_SHAP_ARTIFACT"
    write_csv_atomic(per_feature, output_dir / "feature_stability" / "e12_per_feature_stability.csv")

    # 4. Performance sensitivity across existing WP02 L1/MI/SHAP counts vs full FS-B LR.
    agg_df = wp02_bundle["aggregate_metrics"]
    lr_exps = ["E01_FS_B_logistic_regression"] + [
        f"E04_logistic_regression_{m}_{k_val}"
        for m in ("l1", "mi", "shap")
        for k_val in wp02_bundle["provenance"]["config"]["counts"]
    ]
    sens_df = agg_df[agg_df["experiment"].isin(lr_exps)].copy()
    if len(sens_df):
        c01_row = sens_df[sens_df["experiment"] == "E01_FS_B_logistic_regression"]
        if len(c01_row):
            base_ap = float(c01_row.iloc[0]["average_precision"])
            base_auc = float(c01_row.iloc[0]["auroc"])
            base_brier = float(c01_row.iloc[0]["brier"])
            sens_df["delta_ap_vs_c01"] = sens_df["average_precision"] - base_ap
            sens_df["delta_auroc_vs_c01"] = sens_df["auroc"] - base_auc
            sens_df["delta_brier_vs_c01"] = sens_df["brier"] - base_brier
    write_csv_atomic(sens_df, output_dir / "feature_stability" / "e12_performance_sensitivity.csv")

    report_doc = {
        "experiment": "E12_feature_selection_stability",
        "data_mode": mode,
        "focus_candidate": "C03",
        "focus_experiment": "E04_logistic_regression_l1_30",
        "top_k_requested": top_k,
        "effective_top_k": eff_k,
        "n_fs_b_predictors": len(fs_b_names),
        "shap_artifacts_available": shap_artifacts_available,
        "shap_status": "AVAILABLE" if shap_artifacts_available else "UNAVAILABLE_MISSING_SHAP_ARTIFACT",
        "method_summaries": method_summaries,
        "methodological_warnings": [
            fold_registry["statistical_independence_warning"],
            "Correlated predictors in the same clinical redundancy group can trade ranks across folds; lower individual selection frequency does not imply clinical unimportance.",
            "SHAP stability is reported for descriptive comparison only; no claim of SHAP superiority is made without verified out-of-sample evidence.",
        ],
    }
    write_json(output_dir / "feature_stability" / "e12_stability_report.json", report_doc)

    return {
        "report": report_doc,
        "per_feature_df": per_feature,
        "method_summary_df": pd.DataFrame(method_summaries),
        "sensitivity_df": sens_df,
    }
