"""Deterministic 300-DPI PNG and SVG figure generator from saved WP04-A result tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wp04a.io_utils import read_json

plt.rcParams.update({"svg.hashsalt": "WP04A-v1", "font.size": 9, "figure.figsize": (9, 6)})

CANDIDATE_COLORS = {
    "C01": "#1f77b4",
    "C02": "#d62728",
    "C03": "#2ca02c",
    "C04": "#9467bd",
}

CANDIDATE_LABELS = {
    "C01": "C01: LR FS-B",
    "C02": "C02: XGBoost Full",
    "C03": "C03: LR L1-30",
    "C04": "C04: Nested LR",
}


def _save_fig(output_dir: Path, name: str) -> None:
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(fig_dir / f"{name}.png", dpi=300, metadata={"Software": "WP04-A"})
    plt.savefig(fig_dir / f"{name}.svg", metadata={"Date": None})
    plt.close()


def _subtitle(data_source: str, extra: str = "") -> str:
    base = f"WP04-A Development-Only | Source: {data_source} | Holdout Sealed"
    return f"{base} | {extra}" if extra else base


def generate_all_wp04a_figures(output_dir: Path) -> list[str]:
    """Deterministically generate all 8 required WP04-A PNG (300 DPI) and SVG figures."""
    output_dir = Path(output_dir)
    t18 = pd.read_csv(output_dir / "tables" / "T18_cohort_sensitivity_analysis.csv")
    t19 = pd.read_csv(output_dir / "tables" / "T19_missingness_robustness_analysis.csv")
    t20 = pd.read_csv(output_dir / "tables" / "T20_subgroup_performance_and_uncertainty.csv")
    t21 = pd.read_csv(output_dir / "tables" / "T21_full_vs_reduced_feature_efficiency.csv")
    t22 = pd.read_csv(output_dir / "tables" / "T22_feature_selection_stability_and_ranking_diagnostics.csv")
    t23 = pd.read_csv(output_dir / "tables" / "T23_clinical_utility_and_baseline_comparison.csv")
    dca_snap = pd.read_csv(output_dir / "clinical_utility" / "e19_dca_curves_snapshot.csv")
    e17_doc = read_json(output_dir / "feature_efficiency" / "e17_feature_efficiency_report.json")

    data_src = str(t18["data_source_status"].iloc[0])
    generated: list[str] = []

    # 1. Cohort sensitivity performance comparison
    cohorts = ["cohort_A", "cohort_B", "cohort_C", "cohort_A_early_event_sensitivity"]
    cohort_labels = ["Cohort A\n(Primary)", "Cohort B\n(Alive)", "Cohort C\n(Home)", "Cohort A\n(Day>1)"]
    sub_18 = t18[
        (t18["calibration_state"] == "uncalibrated")
        & (
            (t18["evaluation_regime"] == "primary_cohort_a_wp03_cached")
            | (t18["evaluation_regime"] == "cohort_specific_fold_local_refit")
        )
    ].copy()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2))
    x = np.arange(len(cohorts))
    for cid in ["C01", "C02", "C03"]:
        ap_vals, auc_vals, prev_vals = [], [], []
        for ck in cohorts:
            r = sub_18[(sub_18["cohort_key"] == ck) & (sub_18["candidate_id"] == cid)]
            ap_vals.append(float(r["average_precision"].iloc[0]) if len(r) else np.nan)
            auc_vals.append(float(r["auroc"].iloc[0]) if len(r) else np.nan)
            prev_vals.append(float(r["prevalence_baseline"].iloc[0]) if len(r) else np.nan)
        axes[0].plot(x, ap_vals, "o-", color=CANDIDATE_COLORS[cid], label=CANDIDATE_LABELS[cid])
        axes[1].plot(x, auc_vals, "o-", color=CANDIDATE_COLORS[cid], label=CANDIDATE_LABELS[cid])
        if cid == "C01":
            axes[0].plot(x, prev_vals, "s--", color="gray", label="Prevalence baseline")
    axes[1].axhline(0.5, ls="--", color="gray", lw=1.0, label="No-skill (0.50)")
    for ax, ylabel in [(axes[0], "Average Precision (Fold-Local Refit)"), (axes[1], "AUROC (Fold-Local Refit)")]:
        ax.set_xticks(x)
        ax.set_xticklabels(cohort_labels, fontsize=8)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(f"Cohort Sensitivity Performance Comparison\n{_subtitle(data_src)}", fontsize=10)
    _save_fig(output_dir, "fig_01_cohort_sensitivity_comparison")
    generated.append("fig_01_cohort_sensitivity_comparison")

    # 2. Missingness robustness comparison
    sub_19_imp = t19[(t19["analysis_type"] == "fold_local_imputation_sensitivity") & (t19["calibration_state"] == "uncalibrated")]
    sub_19_st = t19[(t19["analysis_type"] == "patient_missingness_stratum") & (t19["calibration_state"] == "nested_sigmoid") & (t19["result_availability"] != "SUPPRESSED_SMALL_CELL_PRIVACY")]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2))
    # Left: baseline vs imputation sensitivity AP
    c_list = ["C01", "C02", "C03"]
    base_ap_map = {}
    for cid in c_list:
        r = t18[(t18["cohort_key"] == "cohort_A") & (t18["candidate_id"] == cid) & (t18["calibration_state"] == "uncalibrated")]
        base_ap_map[cid] = float(r["average_precision"].iloc[0]) if len(r) else np.nan
    xb = np.arange(len(c_list))
    w = 0.35
    axes[0].bar(xb - w / 2, [base_ap_map[c] for c in c_list], width=w, label="Primary WP03 (with indicators / native NaN)", color="#1f77b4")
    imp_vals = []
    for c in c_list:
        r = sub_19_imp[sub_19_imp["candidate_id"] == c]
        imp_vals.append(float(r["average_precision"].iloc[0]) if len(r) else np.nan)
    axes[0].bar(xb + w / 2, imp_vals, width=w, label="Sensitivity (no indicators / median XGB)", color="#ff7f0e")
    axes[0].set_xticks(xb)
    axes[0].set_xticklabels([CANDIDATE_LABELS[c] for c in c_list], fontsize=8)
    axes[0].set_ylabel("Average Precision")
    axes[0].set_title("Fold-Local Missingness Strategy Sensitivity")
    axes[0].legend(fontsize=7.5)
    axes[0].grid(axis="y", alpha=0.25)

    # Right: non-suppressed patient missingness strata
    if len(sub_19_st):
        strata = sub_19_st["stratum_or_imputation"].unique().tolist()
        xs = np.arange(len(strata))
        for cid in ["C01", "C02", "C03"]:
            vals = []
            for st in strata:
                r = sub_19_st[(sub_19_st["stratum_or_imputation"] == st) & (sub_19_st["candidate_id"] == cid)]
                vals.append(float(r["brier"].iloc[0]) if len(r) else np.nan)
            axes[1].plot(xs, vals, "o-", color=CANDIDATE_COLORS[cid], label=CANDIDATE_LABELS[cid])
        axes[1].set_xticks(xs)
        axes[1].set_xticklabels(strata, fontsize=8)
        axes[1].legend(fontsize=8)
    else:
        axes[1].text(0.5, 0.5, "All strata suppressed (<5 cells) or single-stratum", ha="center", va="center")
    axes[1].set_ylabel("Brier Score (Nested Sigmoid)")
    axes[1].set_title("Patient Missingness Burden Strata")
    axes[1].grid(alpha=0.25)
    fig.suptitle(f"Missingness Robustness Analysis\n{_subtitle(data_src)}", fontsize=10)
    _save_fig(output_dir, "fig_02_missingness_robustness_comparison")
    generated.append("fig_02_missingness_robustness_comparison")

    # 3. Subgroup performance with uncertainty
    sub_20 = t20[(t20["calibration_state"] == "uncalibrated") & (t20["candidate_id"].isin(["C01", "C03"])) & (t20["result_availability"] != "SUPPRESSED_SMALL_CELL_PRIVACY") & (t20["auroc"].notna())].copy()
    plt.figure(figsize=(10, 6.2))
    if len(sub_20):
        labels = (sub_20["subgroup_variable"] + ": " + sub_20["subgroup_level"]).unique().tolist()
        y_pos = np.arange(len(labels))
        for offset, cid in [(-0.15, "C01"), (0.15, "C03")]:
            for i, lbl in enumerate(labels):
                var, lvl = lbl.split(": ", 1)
                r = sub_20[(sub_20["subgroup_variable"] == var) & (sub_20["subgroup_level"] == lvl) & (sub_20["candidate_id"] == cid)]
                if len(r):
                    pt = float(r["auroc"].iloc[0])
                    lo = float(r["auroc_ci_95_lower"].iloc[0]) if pd.notna(r["auroc_ci_95_lower"].iloc[0]) else pt
                    hi = float(r["auroc_ci_95_upper"].iloc[0]) if pd.notna(r["auroc_ci_95_upper"].iloc[0]) else pt
                    plt.errorbar(pt, i + offset, xerr=[[max(0.0, pt - lo)], [max(0.0, hi - pt)]], fmt="o", color=CANDIDATE_COLORS[cid], capsize=3, label=CANDIDATE_LABELS[cid] if i == 0 else "")
        plt.axvline(0.5, ls="--", color="gray", lw=1.0)
        plt.yticks(y_pos, labels, fontsize=8)
        plt.gca().invert_yaxis()
        plt.legend(fontsize=8)
    else:
        plt.text(0.5, 0.5, "All subgroups suppressed for small-cell privacy (<5)", ha="center", va="center")
    plt.xlabel("AUROC (95% Conditional Bootstrap CI; Small Cells <5 Masked)")
    plt.title(f"Subgroup Performance & Sampling Uncertainty\n{_subtitle(data_src)}")
    plt.grid(axis="x", alpha=0.25)
    _save_fig(output_dir, "fig_03_subgroup_performance_uncertainty")
    generated.append("fig_03_subgroup_performance_uncertainty")

    # 4. Full versus reduced predictor-set comparison (C01 vs C03)
    metrics_to_plot = ["average_precision", "auroc", "brier", "log_loss"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    sub_21_raw = t21[(t21["state_key"] == "uncalibrated") & (t21["metric_or_attribute"].isin(metrics_to_plot))]
    sub_21_sig = t21[(t21["state_key"] == "nested_sigmoid") & (t21["metric_or_attribute"].isin(metrics_to_plot))]
    xm = np.arange(len(metrics_to_plot))
    for ax, df_s, ttl in [(axes[0], sub_21_raw, "Uncalibrated"), (axes[1], sub_21_sig, "Nested Sigmoid")]:
        c01_v = [float(df_s[df_s["metric_or_attribute"] == m]["c01_full_fs_b"].iloc[0]) for m in metrics_to_plot]
        c03_v = [float(df_s[df_s["metric_or_attribute"] == m]["c03_l1_top30"].iloc[0]) for m in metrics_to_plot]
        ax.bar(xm - 0.18, c01_v, width=0.35, color=CANDIDATE_COLORS["C01"], label="C01: Full FS-B")
        ax.bar(xm + 0.18, c03_v, width=0.35, color=CANDIDATE_COLORS["C03"], label="C03: L1 Top-30")
        ax.set_xticks(xm)
        ax.set_xticklabels(["AP", "AUROC", "Brier", "LogLoss"], fontsize=8.5)
        ax.set_title(ttl)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle(f"Full (C01) vs Reduced L1 Top-30 (C03) Predictor Comparison\n{_subtitle(data_src)}", fontsize=10)
    _save_fig(output_dir, "fig_04_full_vs_reduced_comparison")
    generated.append("fig_04_full_vs_reduced_comparison")

    # 5. Feature selection frequency and stability diagnostics
    top_stab = t22.sort_values(["nonzero_frequency", "selection_frequency_top_k", "mean_rank"], ascending=[False, False, True]).head(20).iloc[::-1]
    plt.figure(figsize=(10, 6.8))
    yf = np.arange(len(top_stab))
    h = 0.35
    plt.barh(yf + h / 2, top_stab["selection_frequency_top_k"], height=h, color="#2ca02c", label="L1 Top-30 Selection Freq (5-fold)")
    plt.barh(yf - h / 2, top_stab["nonzero_frequency"], height=h, color="#1f77b4", label="Nonzero L1 Coef Freq (5-fold)")
    lbls = [
        f"{r.feature} [{r.temporal_eligibility[:5]}]"
        for r in top_stab.itertuples()
    ]
    plt.yticks(yf, lbls, fontsize=7.5)
    plt.xlim(0.0, 1.08)
    plt.xlabel("Proportion of Outer Folds")
    plt.title(f"C03 Selection Frequency vs Nonzero L1 Coefficient Frequency\n{_subtitle(data_src)}")
    plt.legend(fontsize=8)
    plt.grid(axis="x", alpha=0.25)
    _save_fig(output_dir, "fig_05_feature_selection_stability_diagnostics")
    generated.append("fig_05_feature_selection_stability_diagnostics")

    # 6. Feature-efficiency and calibration trade-off
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    n_c01 = float(e17_doc["n_fs_b_predictors"])
    n_c03 = float(e17_doc["c03_target_k"])
    b_sig_1 = float(t21[(t21["state_key"] == "nested_sigmoid") & (t21["metric_or_attribute"] == "brier")]["c01_full_fs_b"].iloc[0])
    b_sig_3 = float(t21[(t21["state_key"] == "nested_sigmoid") & (t21["metric_or_attribute"] == "brier")]["c03_l1_top30"].iloc[0])
    ap_sig_1 = float(t21[(t21["state_key"] == "nested_sigmoid") & (t21["metric_or_attribute"] == "average_precision")]["c01_full_fs_b"].iloc[0])
    ap_sig_3 = float(t21[(t21["state_key"] == "nested_sigmoid") & (t21["metric_or_attribute"] == "average_precision")]["c03_l1_top30"].iloc[0])

    axes[0].scatter([n_c01], [ap_sig_1], s=110, color=CANDIDATE_COLORS["C01"], label=f"C01 ({int(n_c01)} preds)")
    axes[0].scatter([n_c03], [ap_sig_3], s=110, color=CANDIDATE_COLORS["C03"], label=f"C03 ({int(n_c03)} preds)")
    axes[0].set_xlabel("Nominal Original Predictor Count")
    axes[0].set_ylabel("Nested Sigmoid AP")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].scatter([n_c01], [b_sig_1], s=110, color=CANDIDATE_COLORS["C01"], label=f"C01 ({int(n_c01)} preds)")
    axes[1].scatter([n_c03], [b_sig_3], s=110, color=CANDIDATE_COLORS["C03"], label=f"C03 ({int(n_c03)} preds)")
    axes[1].set_xlabel("Nominal Original Predictor Count")
    axes[1].set_ylabel("Nested Sigmoid Brier (lower is better)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    fig.suptitle(f"Feature Efficiency vs Calibration & Discrimination Trade-Off\n{_subtitle(data_src)}", fontsize=10)
    _save_fig(output_dir, "fig_06_feature_efficiency_calibration_tradeoff")
    generated.append("fig_06_feature_efficiency_calibration_tradeoff")

    # 7. Decision-curve comparison against default & OOF prevalence strategies
    plt.figure(figsize=(8.8, 6))
    for cid in ["C01", "C02", "C03", "C04"]:
        sub_d = dca_snap[(dca_snap["candidate_id"] == cid) & (dca_snap["state_key"] == "nested_sigmoid")].sort_values("threshold")
        plt.plot(sub_d["threshold"], sub_d["net_benefit_model"], color=CANDIDATE_COLORS[cid], lw=1.8, label=f"{CANDIDATE_LABELS[cid]} (Nested Sigmoid)")
    ref_d = dca_snap[(dca_snap["candidate_id"] == "C01") & (dca_snap["state_key"] == "nested_sigmoid")].sort_values("threshold")
    prev_d = dca_snap[dca_snap["candidate_id"] == "OOF_PREV"].sort_values("threshold")
    plt.plot(ref_d["threshold"], ref_d["net_benefit_treat_all"], "--", color="black", lw=1.2, label="Treat All")
    plt.plot(ref_d["threshold"], ref_d["net_benefit_treat_none"], ":", color="gray", lw=1.2, label="Treat None (0.0)")
    if len(prev_d):
        plt.plot(prev_d["threshold"], prev_d["net_benefit_model"], "-.", color="#8c564b", lw=1.3, label="OOF Prevalence Baseline")
    plt.ylim(min(-0.05, float(ref_d["net_benefit_treat_all"].min()) * 0.4), max(0.15, float(dca_snap["net_benefit_model"].max()) * 1.25))
    plt.xlabel("Threshold Probability (Exploratory Grid 0.02–0.30)")
    plt.ylabel("Net Benefit")
    plt.title(f"Decision Curve Analysis vs Default & Prevalence Baselines\n{_subtitle(data_src)}")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.25)
    _save_fig(output_dir, "fig_07_decision_curve_utility_summary")
    generated.append("fig_07_decision_curve_utility_summary")

    # 8. Brier Skill Score comparison (against OOF prevalence comparator)
    plt.figure(figsize=(9, 5.2))
    c_ids = ["C01", "C02", "C03", "C04"]
    y_b = np.arange(len(c_ids))
    for offset, st, lbl, col in [(-0.15, "uncalibrated", "Uncalibrated", "#7f7f7f"), (0.15, "nested_sigmoid", "Nested Sigmoid", "#1f77b4")]:
        for i, cid in enumerate(c_ids):
            r = t23[(t23["candidate_id"] == cid) & (t23["state_key"] == st)].iloc[0]
            pt = float(r["bss_vs_oof_prevalence"])
            lo = float(r["bss_oof_ci_95_lower"]) if pd.notna(r["bss_oof_ci_95_lower"]) else pt
            hi = float(r["bss_oof_ci_95_upper"]) if pd.notna(r["bss_oof_ci_95_upper"]) else pt
            plt.errorbar(pt, i + offset, xerr=[[max(0.0, pt - lo)], [max(0.0, hi - pt)]], fmt="o", color=col, capsize=4, label=lbl if i == 0 else "")
    plt.axvline(0.0, ls="--", color="black", lw=1.0, label="OOF Prevalence Baseline (BSS=0)")
    plt.yticks(y_b, [CANDIDATE_LABELS[c] for c in c_ids])
    plt.gca().invert_yaxis()
    plt.xlabel("Brier Skill Score vs Out-of-Fold Prevalence Predictor (95% Bootstrap CI)")
    plt.title(f"Brier Skill Score Comparison (Out-of-Fold Prevalence Reference)\n{_subtitle(data_src)}")
    plt.legend(fontsize=8)
    plt.grid(axis="x", alpha=0.25)
    _save_fig(output_dir, "fig_08_brier_skill_score_comparison")
    generated.append("fig_08_brier_skill_score_comparison")

    return generated
