"""Stage J: Publication-style offline aggregate figure generation (PNG >=300 DPI + vector SVG)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dataset_inspection.governance import RestrictedSafeLogger

# Okabe-Ito colorblind-accessible palette
PALETTE = {
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "orange": "#E69F00",
    "vermillion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "grey": "#6C757D",
}

SYNTHETIC_WATERMARK = "SYNTHETIC TEST DATA — SOFTWARE VERIFICATION ONLY (NOT RESEARCH FINDINGS)"


def _configure_style() -> None:
    """Apply consistent academic publication typography and axis styling."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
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
    """Attach optional synthetic watermark and export PNG (>=300 DPI) + SVG."""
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
        save_kwargs: dict[str, Any] = {"format": fmt, "bbox_inches": "tight"}
        if fmt == "png":
            save_kwargs["dpi"] = max(300, dpi)
        fig.savefig(out_path, **save_kwargs)
        written.append(out_path)
    plt.close(fig)
    return written


def _plot_missingness_summary_bar(
    payload: dict[str, Any],
    figures_dir: Path,
    dpi: int,
    formats: tuple[str, ...],
    is_synthetic: bool,
) -> list[Path]:
    """Figure 1: Horizontal bar chart of variables with highest missingness (or top 20)."""
    vars_miss = payload.get("missingness", {}).get("variable_missingness", [])
    n_vars = len(vars_miss)
    non_zero = [v for v in vars_miss if float(v.get("pct_missing", 0.0)) > 0.0]
    selected = sorted(non_zero, key=lambda x: float(x["pct_missing"]), reverse=True)[:20]

    fig, ax = plt.subplots(figsize=(9, max(4.5, 0.35 * max(len(selected), 4))))
    if selected:
        selected_rev = list(reversed(selected))
        labels = [
            f"{r['original_column_name']} ({Path(r['table_name']).stem})" for r in selected_rev
        ]
        vals = [float(r["pct_missing"]) for r in selected_rev]
        colors = [
            PALETTE["vermillion"] if v > 40 else (PALETTE["orange"] if v > 20 else PALETTE["blue"])
            for v in vals
        ]
        y_pos = np.arange(len(labels))
        bars = ax.barh(y_pos, vals, color=colors, edgecolor="#222222", linewidth=0.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.set_xlim(0, 112)
        ax.set_xlabel("Missing Observations (%)")
        for bar, val in zip(bars, vals):
            ax.text(val + 1.2, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8)
    else:
        ax.text(0.5, 0.5, "No variables exhibit missing observations (0% missing).", ha="center", va="center")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Missing Observations (%)")

    ax.set_title(f"Top Variables by Missingness Rate (p = {n_vars} total variables audited)")
    return _save_figure(fig, "fig_01_missingness_summary_bar", figures_dir, dpi, formats, is_synthetic)


def _plot_missingness_distribution(
    payload: dict[str, Any],
    figures_dir: Path,
    dpi: int,
    formats: tuple[str, ...],
    is_synthetic: bool,
) -> list[Path]:
    """Figure 2: Distribution of variable missingness tiers & histogram."""
    vars_miss = payload.get("missingness", {}).get("variable_missingness", [])
    tier_counts = payload.get("missingness", {}).get("tier_counts", {})
    tiers_order = ["Complete", "Low", "Moderate", "Substantial", "High", "Very high"]
    tier_colors = [
        PALETTE["green"],
        PALETTE["sky"],
        PALETTE["blue"],
        PALETTE["yellow"],
        PALETTE["orange"],
        PALETTE["vermillion"],
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    counts = [int(tier_counts.get(t, 0)) for t in tiers_order]
    bars = ax1.bar(tiers_order, counts, color=tier_colors, edgecolor="#222222", linewidth=0.5)
    ax1.set_title(f"Missingness Tier Counts (p = {len(vars_miss)})")
    ax1.set_ylabel("Number of Variables (count)")
    ax1.set_xlabel("Descriptive Missingness Tier")
    ax1.tick_params(axis="x", rotation=25)
    for bar, cnt in zip(bars, counts):
        ax1.text(bar.get_x() + bar.get_width() / 2, cnt + 0.15, str(cnt), ha="center", va="bottom", fontsize=8)

    pcts = [float(v.get("pct_missing", 0.0)) for v in vars_miss]
    if pcts:
        bins = np.linspace(0, 100, 11)
        ax2.hist(pcts, bins=bins, color=PALETTE["blue"], edgecolor="#222222", alpha=0.85)
    ax2.set_title("Distribution of Variable Missingness (%)")
    ax2.set_xlabel("Variable Missingness (%)")
    ax2.set_ylabel("Number of Variables (count)")
    ax2.set_xlim(0, 100)

    return _save_figure(fig, "fig_02_missingness_distribution", figures_dir, dpi, formats, is_synthetic)


def _plot_variable_type_distribution(
    payload: dict[str, Any],
    figures_dir: Path,
    dpi: int,
    formats: tuple[str, ...],
    is_synthetic: bool,
) -> list[Path]:
    """Figure 3: Distribution of inferred variable semantic types."""
    schema_rows = payload.get("schema_audit", [])
    counts = Counter(r.get("inferred_data_type", "unknown") for r in schema_rows)
    items = sorted(counts.items(), key=lambda x: (-x[1], x[0]))

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    if items:
        labels = [k for k, _ in reversed(items)]
        vals = [v for _, v in reversed(items)]
        y_pos = np.arange(len(labels))
        bars = ax.barh(y_pos, vals, color=PALETTE["sky"], edgecolor="#222222", linewidth=0.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Number of Variables (count)")
        for bar, val in zip(bars, vals):
            ax.text(val + 0.2, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=8)
    ax.set_title(f"Inferred Variable Data Types (p = {len(schema_rows)} audited variables)")
    return _save_figure(fig, "fig_03_variable_type_distribution", figures_dir, dpi, formats, is_synthetic)


def _plot_outcome_prevalence(
    payload: dict[str, Any],
    figures_dir: Path,
    dpi: int,
    formats: tuple[str, ...],
    is_synthetic: bool,
) -> list[Path]:
    """Figure 4: Outcome prevalence bar plot with strictly gated Wilson 95% CIs."""
    outcome_rows = [
        r
        for r in payload.get("outcomes", {}).get("outcome_records", [])
        if r.get("outcome_type") in {"binary_or_categorical", "multicategorical_in_hospital_outcome"}
        and r.get("positive_prevalence") is not None
    ]

    fig, ax = plt.subplots(figsize=(9.5, max(4.5, 0.55 * max(len(outcome_rows), 3))))
    if outcome_rows:
        labels: list[str] = []
        pcts: list[float] = []
        err_low: list[float] = []
        err_high: list[float] = []
        colors: list[str] = []
        ci_notes: list[str] = []

        for r in reversed(outcome_rows):
            denom = int(r["valid_outcome_denominator"])
            pos = int(r["positive_count"])
            prev_pct = float(r["positive_prevalence"]) * 100.0
            ci_l = r.get("wilson_ci_95_lower")
            ci_u = r.get("wilson_ci_95_upper")
            prefix = "[Primary] " if r.get("is_primary_candidate_endpoint") else ""
            labels.append(f"{prefix}{r['exact_column_name']}\n(n = {pos}/{denom})")
            pcts.append(prev_pct)
            colors.append(PALETTE["vermillion"] if r.get("is_primary_candidate_endpoint") else PALETTE["blue"])
            if ci_l is not None and ci_u is not None:
                err_low.append(max(0.0, prev_pct - float(ci_l) * 100.0))
                err_high.append(max(0.0, float(ci_u) * 100.0 - prev_pct))
                ci_notes.append(f"{prev_pct:.1f}% [95% Wilson CI]")
            else:
                err_low.append(0.0)
                err_high.append(0.0)
                status = str(r.get("ci_status", ""))
                if status == "OMITTED_PATIENT_CLUSTERING_UNVERIFIED":
                    short_status = "CI omitted: patient ID unverified"
                elif status == "OMITTED_CLUSTERED_REQUIRES_CLUSTER_AWARE_CI":
                    short_status = "CI omitted: clustered patients"
                else:
                    short_status = f"CI omitted: {status}"
                ci_notes.append(f"{prev_pct:.1f}% ({short_status})")

        y_pos = np.arange(len(labels))
        bars = ax.barh(y_pos, pcts, color=colors, edgecolor="#222222", linewidth=0.6)
        if any(err_low) or any(err_high):
            ax.errorbar(
                pcts,
                y_pos,
                xerr=[err_low, err_high],
                fmt="none",
                ecolor="#111111",
                elinewidth=1.2,
                capsize=3,
            )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        max_x = max([p + eh for p, eh in zip(pcts, err_high)] + [20.0])
        ax.set_xlim(0, min(115.0, max(75.0, max_x * 1.95)))
        ax.set_xlabel("Observed Positive Outcome Prevalence (% of valid non-missing denominator)")
        for idx, (bar, p_val, eh, note) in enumerate(zip(bars, pcts, err_high, ci_notes)):
            ax.text(p_val + eh + 1.2, bar.get_y() + bar.get_height() / 2, note, va="center", fontsize=8)
    else:
        ax.text(0.5, 0.5, "No binary/categorical outcome variables available for plotting.", ha="center", va="center")
        ax.set_xlabel("Prevalence (%)")

    ax.set_title("Candidate Outcome Prevalence & Denominator Coverage")
    return _save_figure(fig, "fig_04_outcome_prevalence", figures_dir, dpi, formats, is_synthetic)


def _plot_clinical_category_distribution(
    payload: dict[str, Any],
    figures_dir: Path,
    dpi: int,
    formats: tuple[str, ...],
    is_synthetic: bool,
) -> list[Path]:
    """Figure 5: Clinical variable categories stacked by classification provenance."""
    schema_rows = payload.get("schema_audit", [])
    cats = sorted({r.get("provisional_category", "Unknown or unresolved") for r in schema_rows})
    sources = ["dictionary_confirmed", "heuristic_pattern", "unresolved"]
    source_colors = {
        "dictionary_confirmed": PALETTE["green"],
        "heuristic_pattern": PALETTE["orange"],
        "unresolved": PALETTE["grey"],
    }

    totals = Counter(r.get("provisional_category", "Unknown or unresolved") for r in schema_rows)
    cats_sorted = sorted(cats, key=lambda c: (totals[c], c))

    fig, ax = plt.subplots(figsize=(9.5, max(4.8, 0.38 * max(len(cats_sorted), 4))))
    if cats_sorted:
        y_pos = np.arange(len(cats_sorted))
        left = np.zeros(len(cats_sorted))
        for src in sources:
            vals = np.array(
                [
                    sum(
                        1
                        for r in schema_rows
                        if r.get("provisional_category") == c and r.get("classification_source") == src
                    )
                    for c in cats_sorted
                ],
                dtype=float,
            )
            ax.barh(
                y_pos,
                vals,
                left=left,
                label=src.replace("_", " "),
                color=source_colors[src],
                edgecolor="#222222",
                linewidth=0.4,
            )
            left += vals

        ax.set_yticks(y_pos)
        ax.set_yticklabels(cats_sorted)
        ax.set_xlabel("Number of Variables (count)")
        ax.legend(title="Classification Basis", loc="lower right")
        for y, tot in zip(y_pos, left):
            ax.text(tot + 0.15, y, str(int(tot)), va="center", fontsize=8)
    ax.set_title(f"Clinical Variable Category Distribution by Provenance (p = {len(schema_rows)})")
    return _save_figure(fig, "fig_05_clinical_category_distribution", figures_dir, dpi, formats, is_synthetic)


def _plot_data_quality_summary(
    payload: dict[str, Any],
    figures_dir: Path,
    dpi: int,
    formats: tuple[str, ...],
    is_synthetic: bool,
) -> list[Path]:
    """Figure 6: Summary of data quality findings by category and severity."""
    issues = payload.get("quality", {}).get("quality_issues", [])
    cat_counts = Counter(i.get("issue_category", "UNKNOWN") for i in issues)
    items = sorted(cat_counts.items(), key=lambda x: (x[1], x[0]))

    fig, ax = plt.subplots(figsize=(9.5, max(4.2, 0.42 * max(len(items), 3))))
    if items:
        labels = [k for k, _ in items]
        vals = [v for _, v in items]
        y_pos = np.arange(len(labels))
        bars = ax.barh(y_pos, vals, color=PALETTE["purple"], edgecolor="#222222", linewidth=0.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Flagged Issue Count (warnings / checks)")
        for bar, val in zip(bars, vals):
            ax.text(val + 0.15, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=8)
    else:
        ax.text(0.5, 0.5, "Zero data quality issues flagged.", ha="center", va="center")
        ax.set_xlabel("Flagged Issue Count")

    ax.set_title(f"Data Quality Issue Summary (total findings = {len(issues)})")
    return _save_figure(fig, "fig_06_data_quality_issue_summary", figures_dir, dpi, formats, is_synthetic)


def generate_descriptive_figures(
    inspection_payload: dict[str, Any],
    figures_dir: Path,
    *,
    dpi: int = 300,
    formats: tuple[str, ...] = ("png", "svg"),
    logger: RestrictedSafeLogger | None = None,
) -> list[Path]:
    """Generate all 6 publication-oriented aggregate figures in PNG (>=300 DPI) and SVG."""
    _configure_style()
    is_synthetic = inspection_payload.get("governance", {}).get("data_mode") == "synthetic"

    outputs: list[Path] = []
    outputs.extend(_plot_missingness_summary_bar(inspection_payload, figures_dir, dpi, formats, is_synthetic))
    outputs.extend(_plot_missingness_distribution(inspection_payload, figures_dir, dpi, formats, is_synthetic))
    outputs.extend(_plot_variable_type_distribution(inspection_payload, figures_dir, dpi, formats, is_synthetic))
    outputs.extend(_plot_outcome_prevalence(inspection_payload, figures_dir, dpi, formats, is_synthetic))
    outputs.extend(_plot_clinical_category_distribution(inspection_payload, figures_dir, dpi, formats, is_synthetic))
    outputs.extend(_plot_data_quality_summary(inspection_payload, figures_dir, dpi, formats, is_synthetic))

    if logger is not None:
        logger.info("STAGE", f"Stage J figures generated: {len(outputs)} figure files in {figures_dir.name}.")
    return outputs
