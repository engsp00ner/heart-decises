"""Deterministic 300-DPI PNG and SVG figure generator from saved WP03 result tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wp03.io_utils import read_json

plt.rcParams.update({"svg.hashsalt": "WP03-v1", "font.size": 9, "figure.figsize": (9, 6)})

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
    plt.savefig(fig_dir / f"{name}.png", dpi=300, metadata={"Software": "WP03"})
    plt.savefig(fig_dir / f"{name}.svg", metadata={"Date": None})
    plt.close()


def _subtitle(data_source: str, extra: str = "") -> str:
    base = f"Development-Only | Exploratory | Source: {data_source} | Holdout Sealed"
    return f"{base} | {extra}" if extra else base


def generate_all_figures(output_dir: Path) -> list[str]:
    """Deterministically generate all 12 WP03 PNG (300 DPI) and SVG figures from saved CSV/JSON files."""
    output_dir = Path(output_dir)
    curves_df = pd.read_csv(output_dir / "discrimination" / "e08_roc_pr_curves.csv")
    t09 = pd.read_csv(output_dir / "tables" / "T09_development_discrimination_ci.csv")
    t10 = pd.read_csv(output_dir / "tables" / "T10_calibration_metrics_before_after.csv")
    t11 = pd.read_csv(output_dir / "tables" / "T11_paired_model_comparisons.csv")
    t13 = pd.read_csv(output_dir / "tables" / "T13_reduced_feature_selection_stability.csv")
    t14 = pd.read_csv(output_dir / "tables" / "T14_final_development_candidate_assessment.csv")
    cal_curves = pd.read_csv(output_dir / "calibration" / "e09_calibration_curves.csv")
    dca_grid = pd.read_csv(output_dir / "decision_curves" / "e11_decision_curve_grid.csv")
    e08_doc = read_json(output_dir / "discrimination" / "e08_discrimination_summary.json")

    data_src = str(t09["data_source_status"].iloc[0])
    prevalence = float(e08_doc["baseline_prevalence"])
    ordered_ids = t09["candidate_id"].tolist()
    generated: list[str] = []

    # 1. Candidate ROC curves
    plt.figure(figsize=(8, 6))
    for cid in ordered_ids:
        sub = curves_df[(curves_df["candidate_id"] == cid) & (curves_df["curve_type"] == "roc")]
        row = t09[t09["candidate_id"] == cid].iloc[0]
        plt.plot(
            sub["x"],
            sub["y"],
            color=CANDIDATE_COLORS[cid],
            lw=1.8,
            label=f"{CANDIDATE_LABELS[cid]} (AUROC={row['auroc']:.3f} [{row['auroc_ci_95_lower']:.3f}, {row['auroc_ci_95_upper']:.3f}])",
        )
    plt.plot([0, 1], [0, 1], "--", color="gray", lw=1.0, label="No-skill reference (0.500)")
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("Sensitivity (True Positive Rate)")
    plt.title(f"Candidate ROC Curves\n{_subtitle(data_src)}")
    plt.legend(loc="lower right", fontsize=8)
    _save_fig(output_dir, "fig_01_candidate_roc_curves")
    generated.append("fig_01_candidate_roc_curves")

    # 2. Candidate PR curves
    plt.figure(figsize=(8, 6))
    for cid in ordered_ids:
        sub = curves_df[(curves_df["candidate_id"] == cid) & (curves_df["curve_type"] == "pr")]
        row = t09[t09["candidate_id"] == cid].iloc[0]
        plt.plot(
            sub["x"],
            sub["y"],
            color=CANDIDATE_COLORS[cid],
            lw=1.8,
            label=f"{CANDIDATE_LABELS[cid]} (AP={row['average_precision']:.3f} [{row['ap_ci_95_lower']:.3f}, {row['ap_ci_95_upper']:.3f}])",
        )
    plt.axhline(prevalence, ls="--", color="gray", lw=1.0, label=f"Baseline prevalence ({prevalence:.3f})")
    plt.xlabel("Recall (Sensitivity)")
    plt.ylabel("Precision (Positive Predictive Value)")
    plt.title(f"Candidate Precision-Recall Curves\n{_subtitle(data_src)}")
    plt.legend(loc="upper right", fontsize=8)
    _save_fig(output_dir, "fig_02_candidate_pr_curves")
    generated.append("fig_02_candidate_pr_curves")

    # 3. AP and AUROC with 95% conditional bootstrap CIs
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    y_pos = np.arange(len(ordered_ids))
    for ax, metric, lo_col, hi_col, ref_val, xlabel in [
        (axes[0], "average_precision", "ap_ci_95_lower", "ap_ci_95_upper", prevalence, "Average Precision (95% Conditional Bootstrap CI)"),
        (axes[1], "auroc", "auroc_ci_95_lower", "auroc_ci_95_upper", 0.5, "AUROC (95% Conditional Bootstrap CI)"),
    ]:
        pts = t09[metric].to_numpy(dtype=float)
        err_lo = pts - t09[lo_col].to_numpy(dtype=float)
        err_hi = t09[hi_col].to_numpy(dtype=float) - pts
        for i, cid in enumerate(ordered_ids):
            ax.errorbar(
                pts[i],
                y_pos[i],
                xerr=[[err_lo[i]], [err_hi[i]]],
                fmt="o",
                color=CANDIDATE_COLORS[cid],
                capsize=4,
                markersize=7,
            )
        ax.axvline(ref_val, ls="--", color="gray", lw=1.0)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([CANDIDATE_LABELS[c] for c in ordered_ids])
    axes[0].invert_yaxis()
    fig.suptitle(f"Discrimination Point Estimates and Conditional OOF Uncertainty\n{_subtitle(data_src)}", fontsize=10)
    _save_fig(output_dir, "fig_03_ap_auroc_confidence_intervals")
    generated.append("fig_03_ap_auroc_confidence_intervals")

    # 4. Paired AP difference visualization
    sub_ap = t11[(t11["state_key"] == "uncalibrated") & (t11["metric"] == "average_precision")].copy()
    plt.figure(figsize=(8.5, 5.2))
    y_p = np.arange(len(sub_ap))
    for idx, row in enumerate(sub_ap.itertuples()):
        color = "#1f77b4" if row.is_primary_reference else "#7f7f7f"
        plt.errorbar(
            row.point_diff,
            idx,
            xerr=[[row.point_diff - row.ci_lower], [row.ci_upper - row.point_diff]],
            fmt="o",
            color=color,
            capsize=4,
            markersize=7,
        )
    plt.axvline(0.0, ls="--", color="black", lw=1.0)
    labels = [
        f"{r.candidate_a} - {r.candidate_b} ({'Primary' if r.is_primary_reference else 'Supp.'})"
        for r in sub_ap.itertuples()
    ]
    plt.yticks(y_p, labels)
    plt.gca().invert_yaxis()
    plt.xlabel("Paired Average Precision Difference (Candidate A - Candidate B, 95% Bootstrap CI)")
    plt.title(f"Exploratory Paired Average Precision Comparisons\n{_subtitle(data_src)}")
    plt.grid(axis="x", alpha=0.3)
    _save_fig(output_dir, "fig_04_paired_ap_differences")
    generated.append("fig_04_paired_ap_differences")

    # 5. Uncalibrated reliability diagrams
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
    for ax, cid in zip(axes.ravel(), ordered_ids):
        c_sub = cal_curves[(cal_curves["candidate_id"] == cid) & (cal_curves["state_key"] == "uncalibrated")]
        m_row = t10[(t10["candidate_id"] == cid) & (t10["state_key"] == "uncalibrated")].iloc[0]
        y_err_lo = np.maximum(0.0, c_sub["observed_event_rate"] - c_sub["wilson_ci_95_lower"])
        y_err_hi = np.maximum(0.0, c_sub["wilson_ci_95_upper"] - c_sub["observed_event_rate"])
        ax.errorbar(
            c_sub["mean_predicted_prob"],
            c_sub["observed_event_rate"],
            yerr=[y_err_lo, y_err_hi],
            fmt="o-",
            color=CANDIDATE_COLORS[cid],
            capsize=3,
        )
        max_lim = min(1.0, max(0.35, float(c_sub["mean_predicted_prob"].max()), float(c_sub["wilson_ci_95_upper"].max())) * 1.05)
        ax.plot([0, max_lim], [0, max_lim], "--", color="gray", lw=1.0)
        slope_str = f"{m_row['calibration_slope']:.2f}" if pd.notna(m_row["calibration_slope"]) else "NA"
        ax.set_title(f"{CANDIDATE_LABELS[cid]} (Brier={m_row['brier']:.4f}, Slope={slope_str})", fontsize=9)
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Observed Event Rate (95% Wilson CI)")
        ax.grid(alpha=0.25)
    fig.suptitle(f"Uncalibrated Reliability Diagrams\n{_subtitle(data_src)}", fontsize=10)
    _save_fig(output_dir, "fig_05_uncalibrated_reliability_diagrams")
    generated.append("fig_05_uncalibrated_reliability_diagrams")

    # 6. Cross-fitted nested calibrated reliability diagrams
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
    for ax, cid in zip(axes.ravel(), ordered_ids):
        for skey, ls, lbl in [
            ("nested_sigmoid", "-", "Nested Sigmoid"),
            ("nested_isotonic", "--", "Nested Isotonic"),
        ]:
            c_sub = cal_curves[(cal_curves["candidate_id"] == cid) & (cal_curves["state_key"] == skey)]
            ax.plot(
                c_sub["mean_predicted_prob"],
                c_sub["observed_event_rate"],
                marker="o",
                linestyle=ls,
                label=lbl,
            )
        ax.plot([0, 0.6], [0, 0.6], ":", color="gray", lw=1.0)
        ax.set_title(f"{CANDIDATE_LABELS[cid]} (Track A Nested Calibration)", fontsize=9)
        ax.set_xlabel("Mean Calibrated Probability")
        ax.set_ylabel("Observed Event Rate")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    fig.suptitle(f"Cross-Fitted Nested Calibrated Reliability Diagrams\n{_subtitle(data_src)}", fontsize=10)
    _save_fig(output_dir, "fig_06_calibrated_reliability_diagrams")
    generated.append("fig_06_calibrated_reliability_diagrams")

    # 7. Brier and Log Loss comparisons before and after nested calibration
    sub_cal = t10[t10["state_key"].isin(["uncalibrated", "nested_sigmoid", "nested_isotonic"])].copy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    x = np.arange(len(ordered_ids))
    width = 0.25
    states = [("uncalibrated", "Uncalibrated", "#7f7f7f"), ("nested_sigmoid", "Nested Sigmoid", "#1f77b4"), ("nested_isotonic", "Nested Isotonic", "#ff7f0e")]
    for ax, metric, ylabel in [(axes[0], "brier", "Brier Score (lower is better)"), (axes[1], "log_loss", "Log Loss (lower is better)")]:
        for offset, (skey, slbl, col) in enumerate(states):
            vals = [float(sub_cal[(sub_cal["candidate_id"] == c) & (sub_cal["state_key"] == skey)][metric].iloc[0]) for c in ordered_ids]
            ax.bar(x + (offset - 1) * width, vals, width=width, label=slbl, color=col)
        ax.set_xticks(x)
        ax.set_xticklabels(ordered_ids)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle(f"Proper Scoring Rules Before and After Nested Calibration\n{_subtitle(data_src)}", fontsize=10)
    _save_fig(output_dir, "fig_07_brier_logloss_comparison")
    generated.append("fig_07_brier_logloss_comparison")

    # 8. Calibration intercept and slope comparison
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, metric, ideal, ylabel in [
        (axes[0], "calibration_intercept", 0.0, "Calibration Intercept (ideal = 0.0)"),
        (axes[1], "calibration_slope", 1.0, "Calibration Slope (ideal = 1.0)"),
    ]:
        for offset, (skey, slbl, col) in enumerate(states):
            vals = []
            for c in ordered_ids:
                v = sub_cal[(sub_cal["candidate_id"] == c) & (sub_cal["state_key"] == skey)][metric].iloc[0]
                vals.append(float(v) if pd.notna(v) else 0.0)
            ax.bar(x + (offset - 1) * width, vals, width=width, label=slbl, color=col)
        ax.axhline(ideal, ls="--", color="black", lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(ordered_ids)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle(f"Calibration Intercept and Slope Diagnostics\n{_subtitle(data_src)}", fontsize=10)
    _save_fig(output_dir, "fig_08_calibration_intercept_slope")
    generated.append("fig_08_calibration_intercept_slope")

    # 9. Decision Curve Analysis (using nested_sigmoid probabilities + Treat-All + Treat-None)
    plt.figure(figsize=(8.5, 6))
    for cid in ordered_ids:
        rec_state = str(t14[t14["candidate_id"] == cid]["recommended_calibration_state"].iloc[0])
        sub_dca = dca_grid[(dca_grid["candidate_id"] == cid) & (dca_grid["state_key"] == rec_state)]
        plt.plot(
            sub_dca["threshold"],
            sub_dca["net_benefit_model"],
            color=CANDIDATE_COLORS[cid],
            lw=1.8,
            label=f"{CANDIDATE_LABELS[cid]} ({rec_state})",
        )
    ref_dca = dca_grid[(dca_grid["candidate_id"] == ordered_ids[0]) & (dca_grid["state_key"] == "nested_sigmoid")]
    plt.plot(ref_dca["threshold"], ref_dca["net_benefit_treat_all"], "--", color="black", lw=1.2, label="Treat All")
    plt.plot(ref_dca["threshold"], ref_dca["net_benefit_treat_none"], ":", color="gray", lw=1.2, label="Treat None (0.0)")
    plt.ylim(min(-0.05, float(ref_dca["net_benefit_treat_all"].min()) * 0.4), max(0.15, float(dca_grid["net_benefit_model"].max()) * 1.25))
    plt.xlabel("Decision Threshold Probability (Exploratory Prespecified Grid)")
    plt.ylabel("Net Benefit")
    plt.title(f"Decision Curve Analysis (Selected Calibration States)\n{_subtitle(data_src)}")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.25)
    _save_fig(output_dir, "fig_09_decision_curve_analysis")
    generated.append("fig_09_decision_curve_analysis")

    # 10. Net-benefit difference plots (Delta vs Best Default with 95% CI bands)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5), sharex=True, sharey=True)
    for ax, cid in zip(axes.ravel(), ordered_ids):
        rec_state = str(t14[t14["candidate_id"] == cid]["recommended_calibration_state"].iloc[0])
        sub_dca = dca_grid[(dca_grid["candidate_id"] == cid) & (dca_grid["state_key"] == rec_state)]
        ax.plot(sub_dca["threshold"], sub_dca["delta_nb_vs_best_default"], color=CANDIDATE_COLORS[cid], lw=1.8)
        ax.fill_between(
            sub_dca["threshold"],
            sub_dca["delta_nb_vs_best_default_ci_lower"],
            sub_dca["delta_nb_vs_best_default_ci_upper"],
            color=CANDIDATE_COLORS[cid],
            alpha=0.2,
        )
        ax.axhline(0.0, ls="--", color="black", lw=1.0)
        ax.set_title(f"{CANDIDATE_LABELS[cid]} ({rec_state})", fontsize=9)
        ax.set_xlabel("Threshold Probability")
        ax.set_ylabel("Incremental Net Benefit vs Best Default")
        ax.grid(alpha=0.25)
    fig.suptitle(f"Incremental Net Benefit vs Best Default Policy (95% Bootstrap Band)\n{_subtitle(data_src)}", fontsize=10)
    _save_fig(output_dir, "fig_10_net_benefit_differences")
    generated.append("fig_10_net_benefit_differences")

    # 11. L1 Top-30 feature stability
    top_feats = t13.sort_values(["selection_frequency_top_k", "repeated_l1_selection_freq", "mean_rank"], ascending=[False, False, True]).head(20).iloc[::-1]
    plt.figure(figsize=(9.5, 6.5))
    y_f = np.arange(len(top_feats))
    h = 0.38
    plt.barh(y_f + h / 2, top_feats["selection_frequency_top_k"], height=h, label="Primary 5-fold L1 Top-30 freq", color="#2ca02c")
    rep_vals = top_feats["repeated_l1_selection_freq"].fillna(0.0)
    plt.barh(y_f - h / 2, rep_vals, height=h, label="Repeated 5x5-fold L1 Top-30 freq", color="#98df8a")
    ytick_labels = [
        f"{r.feature}*" if r.correlated_group_member else r.feature
        for r in top_feats.itertuples()
    ]
    plt.yticks(y_f, ytick_labels, fontsize=8)
    plt.xlim(0.0, 1.08)
    plt.xlabel("Selection Frequency (* indicates correlated clinical redundancy group member)")
    plt.title(f"C03 L1 Top-30 Feature Selection Stability\n{_subtitle(data_src)}", pad=26)
    plt.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8, frameon=False)
    plt.grid(axis="x", alpha=0.25)
    _save_fig(output_dir, "fig_11_l1_top30_feature_stability")
    generated.append("fig_11_l1_top30_feature_stability")

    # 12. Model-selection evidence summary
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    y_m = np.arange(len(t14))
    for i, row in enumerate(t14.itertuples()):
        axes[0].errorbar(
            row.average_precision,
            i,
            xerr=[[row.average_precision - row.ap_ci_95_lower], [row.ap_ci_95_upper - row.average_precision]],
            fmt="o",
            color=CANDIDATE_COLORS[row.candidate_id],
            capsize=4,
            markersize=7,
        )
        axes[1].plot(row.uncalibrated_brier, i, "s", color="#7f7f7f", label="Uncalibrated Brier" if i == 0 else "")
        axes[1].plot(row.calibrated_brier_nested, i, "D", color=CANDIDATE_COLORS[row.candidate_id])
    axes[1].plot([], [], "D", color="black", label="Selected Nested Cal. Brier")
    axes[0].axvline(prevalence, ls="--", color="gray", lw=1.0)
    axes[0].set_xlabel("Average Precision (95% Conditional CI)")
    axes[1].set_xlabel("Brier Score (Uncalibrated vs Selected Nested Calibration)")
    axes[0].set_yticks(y_m)
    axes[0].set_yticklabels([f"{r.candidate_id} ({r.wp04_disposition})" for r in t14.itertuples()], fontsize=8)
    axes[0].invert_yaxis()
    axes[0].grid(axis="x", alpha=0.25)
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.suptitle(f"Model Selection Evidence Summary Across Preserved Candidates\n{_subtitle(data_src)}", fontsize=10)
    _save_fig(output_dir, "fig_12_model_selection_evidence_summary")
    generated.append("fig_12_model_selection_evidence_summary")

    return generated
