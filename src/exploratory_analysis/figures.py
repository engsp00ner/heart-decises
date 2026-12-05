"""Publication-grade Phase 05 figures (300 DPI PNG + vector SVG; development-only feature plots)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from preprocessing.feature_types import FeatureTypeRecord

PALETTE = {
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "orange": "#E69F00",
    "vermillion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "grey": "#6C757D",
    "dark": "#1F2933",
}
SYNTHETIC_WATERMARK = "SYNTHETIC TEST DATA — SOFTWARE VERIFICATION ONLY (NOT RESEARCH FINDINGS)"

EXPECTED_FIGURE_STEMS = (
    "fig_01_cohort_flow_diagram",
    "fig_02_validation_and_preprocessing_workflow",
    "fig_03_development_outcome_distribution",
    "fig_04_clinical_feature_missingness",
    "fig_05_numeric_correlation_heatmap",
    "fig_06_selected_clinical_feature_distributions",
    "fig_07_exploratory_effect_size_forest",
    "fig_08_feature_type_and_category_distribution",
)


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "svg.hashsalt": "heart-failure-phase05-deterministic",
        }
    )


def _save_figure(
    fig: plt.Figure,
    stem: str,
    figures_dir: Path,
    dpi: int,
    formats: tuple[str, ...],
    is_synthetic: bool,
) -> list[Path]:
    if is_synthetic:
        fig.text(
            0.5,
            0.01,
            SYNTHETIC_WATERMARK,
            ha="center",
            va="bottom",
            fontsize=8,
            color="#A02020",
            fontweight="bold",
        )
        fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    else:
        fig.tight_layout()

    figures_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for fmt in formats:
        out_path = figures_dir / f"{stem}.{fmt}"
        kwargs: dict[str, Any] = {"format": fmt, "bbox_inches": "tight"}
        if fmt == "png":
            kwargs["dpi"] = max(300, dpi)
            kwargs["metadata"] = {"Software": "heart-failure-phase05"}
        elif fmt == "svg":
            kwargs["metadata"] = {"Date": None}
        fig.savefig(out_path, **kwargs)
        written.append(out_path)
    plt.close(fig)
    return written


def _box(ax: plt.Axes, x: float, y: float, w: float, h: float, text: str, fc: str, ec: str, bold: bool = False) -> None:
    rect = patches.FancyBboxPatch(
        (x - w / 2.0, y - h / 2.0), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=1.2,
    )
    ax.add_patch(rect)
    ax.text(x, y, text, ha="center", va="center", fontsize=8.4, fontweight="bold" if bold else "normal", color="#111111")


def _plot_fig01_cohort_flow(split_manifest: dict[str, Any], source_n: int | None, figures_dir: Path, dpi: int, fmts: tuple[str, ...], is_syn: bool) -> list[Path]:
    ca = split_manifest["cohort_A"]
    full = ca["full_summary"]
    dev = ca["development_summary"]
    hold = ca["holdout_summary"]
    sens = split_manifest.get("sensitivity_cohorts", {})

    fig, ax = plt.subplots(figsize=(11.0, 6.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    top_txt = f"Source Dataset (dat.csv): N = {source_n}" if source_n is not None else "Frozen Primary Cohort A"
    _box(ax, 0.50, 0.88, 0.52, 0.10, top_txt, "#EBF4FA", PALETTE["blue"], bold=True)
    _box(
        ax, 0.50, 0.68, 0.56, 0.12,
        f"Approved Frozen Primary Cohort A\nN = {full['n_records']} | r28=1: {full['positive_count']} ({full['positive_prevalence']*100:.2f}%) | r28=0: {full['negative_count']}",
        "#E8F6F0", PALETTE["green"], bold=True,
    )
    ax.annotate("", xy=(0.50, 0.745), xytext=(0.50, 0.825), arrowprops=dict(arrowstyle="->", lw=1.3))

    _box(
        ax, 0.28, 0.42, 0.40, 0.14,
        f"Development Partition (80%)\nN = {dev['n_records']} | Pos = {dev['positive_count']} ({dev['positive_prevalence']*100:.2f}%)\nUsed for 5-Fold CV, 5x5 Repeated CV & Phase 05 EDA",
        "#EEF6FB", PALETTE["blue"], bold=True,
    )
    _box(
        ax, 0.74, 0.42, 0.38, 0.14,
        f"Sealed Final Holdout Partition (20%)\nN = {hold['n_records']} | Pos = {hold['positive_count']} ({hold['positive_prevalence']*100:.2f}%)\nISOLATED: Zero EDA, Tuning, or Feature Selection",
        "#FDF2E9", PALETTE["vermillion"], bold=True,
    )
    ax.annotate("", xy=(0.28, 0.495), xytext=(0.43, 0.615), arrowprops=dict(arrowstyle="->", lw=1.3))
    ax.annotate("", xy=(0.74, 0.495), xytext=(0.57, 0.615), arrowprops=dict(arrowstyle="->", lw=1.3))

    sens_lines = [
        f"{k}: Total N={v['total_records']} (Dev={v['development_summary']['n_records']}, Hold={v['holdout_summary']['n_records']})"
        for k, v in sens.items()
    ]
    _box(
        ax, 0.50, 0.14, 0.84, 0.18,
        "Sensitivity Cohorts (Strictly Inheriting Cohort A Patient Partitions)\n" + "\n".join(sens_lines),
        "#F8F9FA", PALETTE["grey"],
    )
    ax.annotate("", xy=(0.50, 0.235), xytext=(0.28, 0.345), arrowprops=dict(arrowstyle="->", lw=1.1, ls="--"))
    ax.set_title("Frozen Cohort Allocation & Patient-Level Development / Holdout Split")
    return _save_figure(fig, "fig_01_cohort_flow_diagram", figures_dir, dpi, fmts, is_syn)


def _plot_fig02_workflow(val_cfg: dict[str, Any], figures_dir: Path, dpi: int, fmts: tuple[str, ...], is_syn: bool) -> list[Path]:
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    steps = [
        (0.11, "1. Frozen Cohort A\n& Approved FS-A/FS-B\n(SHA-256 Gate)", "#E8F6F0", PALETTE["green"]),
        (0.30, "2. Patient-Level Split\n80% Dev / 20% Sealed\n(inpatient.number)", "#EBF4FA", PALETTE["blue"]),
        (0.50, f"3. Outer {val_cfg.get('outer_cv_folds', 5)}-Fold CV\n+ 5x5 Repeated CV\n+ {val_cfg.get('nested_inner_cv_folds', 3)}-Fold Inner CV", "#EEF6FB", PALETTE["sky"]),
        (0.70, "4. Fold-Local Transform\nTrain-Only Impute/Scale\nOne-Hot & Feature Map", "#FEF9E7", PALETTE["orange"]),
        (0.89, "5. WP02 Baseline &\nCross-Fitted OOF\nHoldout Locked", "#F5EEF8", PALETTE["purple"]),
    ]
    for idx, (cx, txt, fc, ec) in enumerate(steps):
        _box(ax, cx, 0.56, 0.16, 0.34, txt, fc, ec, bold=True)
        if idx < len(steps) - 1:
            ax.annotate("", xy=(steps[idx + 1][0] - 0.085, 0.56), xytext=(cx + 0.085, 0.56), arrowprops=dict(arrowstyle="->", lw=1.4))

    _box(
        ax, 0.50, 0.16, 0.88, 0.18,
        "Non-Negotiable Leakage Guard: Holdout features remain sealed throughout EDA, preprocessing, feature selection, tuning, and OOF calibration.",
        "#FDF2E9", PALETTE["vermillion"],
    )
    ax.set_title("Phase 04 Leakage-Safe Patient-Level Validation & Preprocessing Workflow")
    return _save_figure(fig, "fig_02_validation_and_preprocessing_workflow", figures_dir, dpi, fmts, is_syn)


def _plot_fig03_outcome_dist(class_dist: dict[str, Any], figures_dir: Path, dpi: int, fmts: tuple[str, ...], is_syn: bool) -> list[Path]:
    pos = int(class_dist["development_positive"])
    neg = int(class_dist["development_negative"])
    tot = int(class_dist["development_total"])
    prev = float(class_dist["development_prevalence"]) * 100.0

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    bars = ax.bar(
        ["Negative (r28 = 0)", "Positive (r28 = 1)"],
        [neg, pos],
        color=[PALETTE["blue"], PALETTE["vermillion"]],
        edgecolor="#222222",
        width=0.55,
    )
    for bar, cnt in zip(bars, [neg, pos]):
        pct = cnt / max(1, tot) * 100.0
        ax.text(bar.get_x() + bar.get_width() / 2, cnt + max(1.0, tot * 0.02), f"n = {cnt}\n({pct:.2f}%)", ha="center", va="bottom", fontweight="bold")
    ax.set_ylim(0, max(neg, pos) * 1.22)
    ax.set_ylabel("Number of Development Patients (count)")
    ax.set_title(f"Development Outcome Distribution (N = {tot}, Prevalence = {prev:.2f}%)")
    return _save_figure(fig, "fig_03_development_outcome_distribution", figures_dir, dpi, fmts, is_syn)


def _plot_fig04_missingness(miss_rows: list[dict[str, Any]], n_dev: int, figures_dir: Path, dpi: int, fmts: tuple[str, ...], is_syn: bool) -> list[Path]:
    nonzero = [r for r in miss_rows if r["pct_missing"] > 0][:25]
    if not nonzero:
        nonzero = miss_rows[:15]
    nonzero = list(reversed(nonzero))

    fig, ax = plt.subplots(figsize=(9.5, max(4.8, 0.32 * len(nonzero))))
    y = np.arange(len(nonzero))
    vals = [r["pct_missing"] for r in nonzero]
    colors = [PALETTE["vermillion"] if r["pct_missing"] >= 50.0 else (PALETTE["orange"] if r["pct_missing"] >= 20.0 else PALETTE["blue"]) for r in nonzero]
    bars = ax.barh(y, vals, color=colors, edgecolor="#222222", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels([r["feature_name"] for r in nonzero])
    ax.set_xlim(0, 112)
    ax.set_xlabel(f"Missingness in Development Partition (% of N = {n_dev})")
    for bar, r in zip(bars, nonzero):
        ax.text(r["pct_missing"] + 1.0, bar.get_y() + bar.get_height() / 2, f"{r['pct_missing']:.1f}% ({r['n_missing']})", va="center", fontsize=8)
    ax.set_title(f"Development Feature Missingness Ranking (Top {len(nonzero)} Predictors)")
    return _save_figure(fig, "fig_04_clinical_feature_missingness", figures_dir, dpi, fmts, is_syn)


def _plot_fig05_corr_heatmap(spearman_df: pd.DataFrame, figures_dir: Path, dpi: int, fmts: tuple[str, ...], is_syn: bool) -> list[Path]:
    if spearman_df.shape[0] > 25:
        # Select top 25 features with highest off-diagonal absolute correlation
        abs_arr = spearman_df.abs().to_numpy(dtype=float, copy=True)
        np.fill_diagonal(abs_arr, 0.0)
        max_abs = pd.Series(abs_arr.max(axis=1), index=spearman_df.index)
        top_cols = max_abs.sort_values(ascending=False).head(25).index.tolist()
        mat = spearman_df.loc[top_cols, top_cols]
    else:
        mat = spearman_df

    fig, ax = plt.subplots(figsize=(max(6.5, 0.35 * len(mat) + 2.0), max(5.5, 0.35 * len(mat) + 1.6)))
    if len(mat) >= 2:
        im = ax.imshow(mat.to_numpy(dtype=float), cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
        ax.set_xticks(np.arange(len(mat.columns)))
        ax.set_yticks(np.arange(len(mat.index)))
        ax.set_xticklabels(mat.columns, rotation=45, ha="right", fontsize=7.5)
        ax.set_yticklabels(mat.index, fontsize=7.5)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Spearman rho")
    else:
        ax.text(0.5, 0.5, "Insufficient numeric features for correlation heatmap", ha="center", va="center")
        ax.axis("off")
    ax.set_title(f"Development Numeric Spearman Correlation Heatmap (p = {len(mat)} features)")
    ax.grid(False)
    return _save_figure(fig, "fig_05_numeric_correlation_heatmap", figures_dir, dpi, fmts, is_syn)


def _plot_fig06_feature_distributions(
    dev_df: pd.DataFrame,
    dev_y: np.ndarray,
    univariate_rows: list[dict[str, Any]],
    provisional_tokens: tuple[str, ...],
    figures_dir: Path,
    dpi: int,
    fmts: tuple[str, ...],
    is_syn: bool,
) -> list[Path]:
    prov = set(provisional_tokens)
    num_tested = [
        r for r in univariate_rows
        if r.get("comparison_family") == "numeric_and_scores" and r.get("test_status") == "TESTED" and r.get("raw_p_value") is not None
    ]
    num_tested.sort(key=lambda r: (float(r["raw_p_value"]), -abs(float(r.get("effect_size_value") or 0.0))))
    selected = [r["feature_name"] for r in num_tested[:6]]
    if not selected:
        selected = [c for c in dev_df.columns[2:8]]

    n_panels = max(1, len(selected))
    ncols = 3 if n_panels >= 3 else n_panels
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.6 * nrows))
    axes_arr = np.atleast_1d(axes).ravel()

    pos_mask = dev_y == 1
    neg_mask = dev_y == 0

    for idx, col in enumerate(selected):
        ax = axes_arr[idx]
        vals = []
        for raw in dev_df[col].tolist():
            s = ("" if raw is None else str(raw)).strip()
            try:
                vals.append(np.nan if (s == "" or s.lower() in prov) else float(s))
            except ValueError:
                vals.append(np.nan)
        arr = np.asarray(vals, dtype="float64")
        v_neg = arr[neg_mask & np.isfinite(arr)]
        v_pos = arr[pos_mask & np.isfinite(arr)]
        bp = ax.boxplot(
            [v_neg, v_pos],
            tick_labels=[f"r28=0\n(n={len(v_neg)})", f"r28=1\n(n={len(v_pos)})"],
            patch_artist=True,
            widths=0.5,
        )
        bp["boxes"][0].set_facecolor(PALETTE["sky"])
        bp["boxes"][1].set_facecolor(PALETTE["vermillion"])
        ax.set_title(col, fontsize=9.5)

    for j in range(len(selected), len(axes_arr)):
        axes_arr[j].axis("off")

    fig.suptitle(f"Selected Development Clinical Feature Distributions by Outcome (N_dev = {len(dev_df)})", fontweight="bold")
    return _save_figure(fig, "fig_06_selected_clinical_feature_distributions", figures_dir, dpi, fmts, is_syn)


def _plot_fig07_effect_size_forest(univariate_rows: list[dict[str, Any]], figures_dir: Path, dpi: int, fmts: tuple[str, ...], is_syn: bool) -> list[Path]:
    num_rows = [
        r for r in univariate_rows
        if r.get("comparison_family") == "numeric_and_scores" and r.get("rank_biserial_r") is not None
    ]
    num_rows.sort(key=lambda r: abs(float(r["rank_biserial_r"])), reverse=True)
    top = list(reversed(num_rows[:20]))

    fig, ax = plt.subplots(figsize=(9.2, max(4.6, 0.32 * max(len(top), 4))))
    if top:
        y = np.arange(len(top))
        vals = [float(r["rank_biserial_r"]) for r in top]
        colors = [PALETTE["vermillion"] if v >= 0 else PALETTE["blue"] for v in vals]
        ax.barh(y, vals, color=colors, edgecolor="#222222", linewidth=0.5)
        ax.axvline(0.0, color="#111111", linewidth=1.1)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{r['feature_name']} (p={r['raw_p_value']:.3g})" for r in top])
        ax.set_xlim(-1.05, 1.05)
        ax.set_xlabel("Rank-Biserial Correlation (Cliff's Delta Equivalent; r28=1 vs r28=0)")
    ax.set_title("Exploratory Development Effect Sizes (Top Numeric Predictors; Not Causal)")
    return _save_figure(fig, "fig_07_exploratory_effect_size_forest", figures_dir, dpi, fmts, is_syn)


def _plot_fig08_feature_types_and_categories(feature_type_records: list[FeatureTypeRecord], figures_dir: Path, dpi: int, fmts: tuple[str, ...], is_syn: bool) -> list[Path]:
    type_counts = Counter(r.clinical_data_type for r in feature_type_records)
    cat_counts = Counter(r.clinical_category for r in feature_type_records)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, max(4.6, 0.30 * max(len(cat_counts), 5))))

    t_items = sorted(type_counts.items(), key=lambda kv: kv[1])
    y1 = np.arange(len(t_items))
    b1 = ax1.barh(y1, [v for _, v in t_items], color=PALETTE["green"], edgecolor="#222222", linewidth=0.5)
    ax1.set_yticks(y1)
    ax1.set_yticklabels([k for k, _ in t_items])
    ax1.set_xlabel("Approved Predictor Count")
    ax1.set_title(f"Clinical Data Types (p = {len(feature_type_records)})")
    for bar, (_, val) in zip(b1, t_items):
        ax1.text(val + 0.2, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=8.5)

    c_items = sorted(cat_counts.items(), key=lambda kv: kv[1])
    y2 = np.arange(len(c_items))
    b2 = ax2.barh(y2, [v for _, v in c_items], color=PALETTE["blue"], edgecolor="#222222", linewidth=0.5)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([k for k, _ in c_items])
    ax2.set_xlabel("Approved Predictor Count")
    ax2.set_title("Clinical Feature Categories")
    for bar, (_, val) in zip(b2, c_items):
        ax2.text(val + 0.2, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=8.5)

    return _save_figure(fig, "fig_08_feature_type_and_category_distribution", figures_dir, dpi, fmts, is_syn)


def generate_phase_05_figures(
    *,
    phase05_dir: Path,
    data_mode: str,
    dpi: int,
    formats: tuple[str, ...],
    split_manifest: dict[str, Any],
    class_dist: dict[str, Any],
    miss_res: dict[str, Any],
    corr_res: dict[str, Any],
    stat_res: dict[str, Any],
    dev_df: pd.DataFrame,
    dev_y: np.ndarray,
    feature_type_records: list[FeatureTypeRecord],
    provisional_tokens: tuple[str, ...],
    source_population_count: int | None = None,
) -> list[Path]:
    """Generate all 8 required Phase 05 figures in PNG (>=300 DPI) and vector SVG."""
    _configure_style()
    figures_dir = phase05_dir / "figures"
    is_syn = data_mode == "synthetic"

    outputs: list[Path] = []
    outputs.extend(_plot_fig01_cohort_flow(split_manifest, source_n=source_population_count, figures_dir=figures_dir, dpi=dpi, fmts=formats, is_syn=is_syn))
    outputs.extend(_plot_fig02_workflow(split_manifest["validation_design"], figures_dir, dpi, formats, is_syn))
    outputs.extend(_plot_fig03_outcome_dist(class_dist, figures_dir, dpi, formats, is_syn))
    outputs.extend(_plot_fig04_missingness(miss_res["missingness_ranking"], len(dev_df), figures_dir, dpi, formats, is_syn))
    outputs.extend(_plot_fig05_corr_heatmap(corr_res["spearman_matrix"], figures_dir, dpi, formats, is_syn))
    outputs.extend(_plot_fig06_feature_distributions(dev_df, dev_y, stat_res["univariate_results"], provisional_tokens, figures_dir, dpi, formats, is_syn))
    outputs.extend(_plot_fig07_effect_size_forest(stat_res["univariate_results"], figures_dir, dpi, formats, is_syn))
    outputs.extend(_plot_fig08_feature_types_and_categories(feature_type_records, figures_dir, dpi, formats, is_syn))
    return outputs
