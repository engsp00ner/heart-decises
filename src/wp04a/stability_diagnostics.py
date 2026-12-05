"""Experiment E18: Feature selection stability, zero-importance ranking diagnostics, and SHAP comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wp03.io_utils import read_json
from wp04a.io_utils import add_table_metadata, data_source_label, write_csv_atomic, write_json


def diagnose_zero_importance_rankings(
    primary_rankings_df: pd.DataFrame,
    fs_b_cols: list[str],
    top_k: int = 30,
) -> dict[str, Any]:
    """Verify exact ranking implementation and quantify zero-coefficient padding inside Top-K."""
    eff_k = min(int(top_k), len(fs_b_cols))
    fold_diagnostics: list[dict[str, Any]] = []
    exact_match_all_folds = True

    for fid, grp in primary_rankings_df.groupby("fold"):
        g = grp.sort_values("rank").reset_index(drop=True)
        scores = dict(zip(g["feature"], g["importance"]))
        expected_order = sorted(g["feature"].tolist(), key=lambda n: (-float(scores[n]), n))
        observed_order = g["feature"].tolist()
        matches_exact = observed_order == expected_order
        exact_match_all_folds = exact_match_all_folds and matches_exact

        top_sub = g[g["selected_top_k"] == 1]
        n_nonzero_total = int((g["importance"] > 0.0).sum())
        n_nonzero_in_topk = int((top_sub["importance"] > 0.0).sum())
        n_zero_padded = int((top_sub["importance"] == 0.0).sum())
        fold_diagnostics.append(
            {
                "fold": int(fid),
                "n_features": int(len(g)),
                "effective_top_k": eff_k,
                "n_nonzero_l1_total": n_nonzero_total,
                "n_nonzero_in_top_k": n_nonzero_in_topk,
                "n_zero_importance_padded_in_top_k": n_zero_padded,
                "ranking_matches_neg_score_then_alpha": matches_exact,
            }
        )

    mean_nz = float(np.mean([d["n_nonzero_l1_total"] for d in fold_diagnostics])) if fold_diagnostics else 0.0
    mean_pad = float(np.mean([d["n_zero_importance_padded_in_top_k"] for d in fold_diagnostics])) if fold_diagnostics else 0.0

    if not exact_match_all_folds:
        mechanism = "RANKING_IMPLEMENTATION_DISCREPANCY_DETECTED"
    elif mean_pad > 0:
        mechanism = "TIED_ZERO_COEFFICIENTS_WITH_ALPHABETICAL_TIE_BREAKER_AND_FIXED_TOP_K_PADDING"
    else:
        mechanism = "NO_ZERO_PADDING_ALL_TOP_K_HAVE_NONZERO_L1_COEFFICIENTS"

    return {
        "effective_top_k": eff_k,
        "exact_match_to_neg_score_then_alphabetical_all_folds": exact_match_all_folds,
        "mean_nonzero_l1_per_fold": mean_nz,
        "mean_zero_padded_slots_per_fold": mean_pad,
        "mechanism_diagnosis": mechanism,
        "fold_diagnostics": fold_diagnostics,
        "scientific_interpretation": (
            "Zero L1 coefficient magnitude at C=0.1 reflects regularization sparsity and collinearity across "
            "clinical redundancy groups, NOT proof of clinical irrelevance. When fewer than K features have "
            "nonzero L1 coefficients, deterministic sorting by (-|coef|, feature_name) pads Top-K alphabetically."
        ),
    }


def run_e18_stability_diagnostics(
    wp01_bundle: dict[str, Any],
    wp02_bundle: dict[str, Any],
    wp03_bundle: dict[str, Any],
    e14_result: dict[str, Any],
    config: dict[str, Any],
    output_dir: Path,
    mode: str,
) -> dict[str, Any]:
    """Run Experiment E18 reusing WP02/WP03 stability artifacts and E14 timing classifications."""
    data_src = data_source_label(mode)
    fs_b_cols = list(wp01_bundle["gate"]["approved_fs_b"])
    per_feat_df: pd.DataFrame = wp03_bundle["e12_per_feature_df"].copy()
    method_sum_df: pd.DataFrame = wp03_bundle["e12_method_summary_df"].copy()
    prim_rank_df: pd.DataFrame = wp03_bundle["e12_primary_rankings_df"].copy()
    e12_report: dict[str, Any] = wp03_bundle["e12_report"]
    t16_df: pd.DataFrame = e14_result["t16_df"]

    top_k = int(e12_report.get("top_k_requested", 30))
    zero_diag = diagnose_zero_importance_rankings(prim_rank_df, fs_b_cols, top_k=top_k)

    # Merge MI 5-fold and SHAP 5-fold details from WP02 without recomputing WP02/WP03
    wp02_dir: Path = wp02_bundle["wp02_dir"]
    mi_map_freq: dict[str, float] = {}
    mi_map_rank: dict[str, float] = {}
    mi_path = wp02_dir / "checkpoints" / "E04_logistic_regression_mi_30" / "details.json"
    if mi_path.is_file():
        mi_det = read_json(mi_path)
        for feat in fs_b_cols:
            sel_cnt = sum(1 for d in mi_det if feat in d.get("selected", []))
            ranks = []
            for d in mi_det:
                sc = d.get("importance", {})
                order = sorted(fs_b_cols, key=lambda n: (-float(sc.get(n, 0.0)), n))
                ranks.append(order.index(feat) + 1)
            mi_map_freq[feat] = sel_cnt / max(1, len(mi_det))
            mi_map_rank[feat] = float(np.mean(ranks))

    timing_map = dict(zip(t16_df["original_feature_name"], t16_df["temporal_eligibility"]))
    conf_map = dict(zip(t16_df["original_feature_name"], t16_df["evidence_confidence"]))

    merged = per_feat_df.copy()
    merged["mi_5fold_selection_freq"] = [mi_map_freq.get(f, np.nan) for f in merged["feature"]]
    merged["mi_5fold_mean_rank"] = [mi_map_rank.get(f, np.nan) for f in merged["feature"]]
    merged["temporal_eligibility"] = [timing_map.get(f, "UNLISTED") for f in merged["feature"]]
    merged["timing_evidence_confidence"] = [conf_map.get(f, "UNKNOWN") for f in merged["feature"]]
    merged["zero_importance_favorable_rank_flag"] = (merged["importance_mean"] == 0.0) & (
        merged["selection_frequency_top_k"] > 0.0
    )
    merged["zero_importance_explanation"] = [
        zero_diag["mechanism_diagnosis"] if flag else "NONZERO_L1_COEFFICIENT"
        for flag in merged["zero_importance_favorable_rank_flag"]
    ]

    t22_df = add_table_metadata(
        merged,
        data_source=data_src,
        evaluation_scope="development_training_folds_reused_from_wp02_wp03",
        applicable_cohort="cohort_A_development",
        candidate_configuration="C03_E04_logistic_regression_l1_30_vs_MI_and_SHAP",
        exploratory_status="exploratory_stability_diagnostics_no_shap_superiority_claim",
        result_availability="AVAILABLE",
        statistical_limitations=(
            "Cross-validation evaluates the fold-local L1 Top-30 procedure, NOT one fixed global 30-predictor list. "
            "Repeated 5x5 folds share patients and are non-independent."
        ),
    )
    write_csv_atomic(
        t22_df,
        output_dir / "tables" / "T22_feature_selection_stability_and_ranking_diagnostics.csv",
    )

    l1_5f = method_sum_df[method_sum_df["regime"] == "l1_primary_5fold"].iloc[0]
    l1_rep = method_sum_df[method_sum_df["regime"] == "l1_repeated_5x5fold"]
    n_always_selected = int((merged["selection_frequency_top_k"] == 1.0).sum())
    n_always_nonzero = int((merged["nonzero_frequency"] == 1.0).sum())
    n_zero_fav_rank = int(merged["zero_importance_favorable_rank_flag"].sum())
    consistently_selected_uncertain = merged.loc[
        (merged["selection_frequency_top_k"] >= 0.8)
        & (merged["temporal_eligibility"].isin(["TIMING_UNCERTAIN", "INSUFFICIENT_DOCUMENTATION"])),
        "feature",
    ].tolist()

    report_doc = {
        "experiment": "E18_feature_stability_and_shap_comparison",
        "data_mode": mode,
        "reused_wp02_wp03_artifacts": True,
        "l1_primary_5fold_mean_jaccard": float(l1_5f["mean_jaccard"]),
        "l1_primary_5fold_mean_spearman": float(l1_5f["mean_spearman"]),
        "l1_repeated_5x5fold_mean_jaccard": float(l1_rep.iloc[0]["mean_jaccard"]) if len(l1_rep) else np.nan,
        "n_always_selected_top_k": n_always_selected,
        "n_always_nonzero_l1": n_always_nonzero,
        "n_zero_importance_favorable_rank": n_zero_fav_rank,
        "consistently_selected_timing_uncertain": consistently_selected_uncertain,
        "shap_status": e12_report.get("shap_status", "UNAVAILABLE"),
        "shap_outperformed_conventional_selection_claimed": False,
        "procedure_vs_fixed_subset_distinction": (
            "WP02/WP03 cross-validation evaluates the fold-local L1 Top-30 selection procedure. "
            "A single fixed 30-predictor list fitted on full cohort_A_development.csv is generated only for "
            "WP04-B freeze deployment and must never be evaluated retrospectively using prior CV OOF metrics."
        ),
        "method_stability_summary": method_sum_df.to_dict(orient="records"),
        **zero_diag,
    }
    stab_dir = output_dir / "stability_diagnostics"
    write_json(stab_dir / "e18_stability_diagnostics_report.json", report_doc)

    md_lines = [
        "# Experiment E18 — Feature Stability & Ranking Diagnostics Report",
        "",
        f"- **Data Mode**: `{mode}` (`{data_src}`)",
        f"- **L1 Top-30 Primary 5-Fold Jaccard / Spearman**: `{report_doc['l1_primary_5fold_mean_jaccard']:.4f}` / `{report_doc['l1_primary_5fold_mean_spearman']:.4f}`",
        f"- **Always Selected in Top-30 (5-Fold)**: `{n_always_selected}` | **Always Nonzero L1 Coef**: `{n_always_nonzero}`",
        f"- **Zero-Importance Predictors with Favorable Top-K Rank**: `{n_zero_fav_rank}` (mean zero-padded slots/fold = `{zero_diag['mean_zero_padded_slots_per_fold']:.2f}` / {zero_diag['effective_top_k']})",
        f"- **Mechanism Diagnosis**: `{zero_diag['mechanism_diagnosis']}`",
        f"- **Consistently Selected (>=80%) Timing-Uncertain Predictors**: `{consistently_selected_uncertain}`",
        f"- **SHAP Artifact Status**: `{report_doc['shap_status']}` (SHAP is descriptive only; no superiority claim over L1/MI).",
        "",
        "## Procedure vs Fixed Subset",
        report_doc["procedure_vs_fixed_subset_distinction"],
        "",
    ]
    (stab_dir / "feature_stability_report.md").write_text("\n".join(md_lines), encoding="utf-8")

    return {"report": report_doc, "t22_df": t22_df}
