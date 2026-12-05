"""Stage M: Publication-style aggregate figures 1 through 8 updated for Phase 03 Corrective Audit."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from cohort_definition.feature_eligibility import VALID_ELIGIBILITY_STATUSES
from cohort_definition.publication_evidence import TIMING_WINDOWS_8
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
    "dark": "#1F2933",
}

SYNTHETIC_WATERMARK = "SYNTHETIC TEST DATA — SOFTWARE VERIFICATION ONLY (NOT RESEARCH FINDINGS)"


def _configure_style() -> None:
    """Apply consistent publication typography and deterministic SVG hash salt."""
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
            "svg.hashsalt": "heart-failure-phase03-deterministic",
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
    """Export figure deterministically in PNG (>=300 DPI) and vector SVG."""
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
            save_kwargs["metadata"] = {"Software": "heart-failure-phase03"}
        elif fmt == "svg":
            save_kwargs["metadata"] = {"Date": None}
        fig.savefig(out_path, **save_kwargs)
        written.append(out_path)
    plt.close(fig)
    return written


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    facecolor: str,
    edgecolor: str = "#222222",
    fontsize: float = 8.2,
    fontweight: str = "normal",
) -> None:
    """Draw a rounded flow diagram box centered at (x, y)."""
    box = patches.FancyBboxPatch(
        (x - w / 2.0, y - h / 2.0),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.1,
    )
    ax.add_patch(box)
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, fontweight=fontweight, color="#111111")


def _plot_cohort_flow_diagram(
    payload: dict[str, Any],
    figures_dir: Path,
    dpi: int,
    formats: tuple[str, ...],
    is_synthetic: bool,
) -> list[Path]:
    """Figure 1: CONSORT/STROBE-style cohort attrition diagram with reconciled EX-08A/B & EX-10A/B."""
    ex_rows = payload["exclusion_log"]
    by_id = {r["rule_id"]: r for r in ex_rows}
    comps = {c["cohort_key"]: c for c in payload["cohort_comparison"]}
    n_init = ex_rows[0]["n_evaluated"] if ex_rows else 0

    ex_a_lines = [
        f"{r['rule_id']}: -{r['n_excluded']}"
        for r in ex_rows
        if r["execution_order"] <= 7 and r["n_excluded"] > 0
    ] or ["EX-01..EX-07: -0 records"]
    ex_a_total = sum(r["n_excluded"] for r in ex_rows if r["execution_order"] <= 7)

    n_08a = by_id.get("EX-08A", {}).get("n_excluded", 0)
    n_08b = by_id.get("EX-08B", {}).get("n_excluded", 0)
    n_09 = by_id.get("EX-09", {}).get("n_excluded", 0)
    n_10a = by_id.get("EX-10A", {}).get("n_excluded", 0)
    n_10b = by_id.get("EX-10B", {}).get("n_excluded", 0)

    ca, cb, cc = comps["cohort_A"], comps["cohort_B"], comps["cohort_C"]

    fig, ax = plt.subplots(figsize=(11.5, 7.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _draw_box(
        ax,
        0.33,
        0.90,
        0.50,
        0.10,
        f"Source Clinical Table (dat.csv)\nInitial Records: N = {n_init}",
        "#EBF4FA",
        edgecolor=PALETTE["blue"],
        fontsize=9.3,
        fontweight="bold",
    )

    _draw_box(
        ax,
        0.78,
        0.73,
        0.40,
        0.18,
        f"Primary Cohort Exclusions (n = {ex_a_total})\n" + "\n".join(ex_a_lines),
        "#FDF2E9",
        edgecolor=PALETTE["vermillion"],
        fontsize=7.9,
    )
    ax.annotate("", xy=(0.57, 0.73), xytext=(0.33, 0.73), arrowprops=dict(arrowstyle="->", lw=1.2, color="#333333"))

    _draw_box(
        ax,
        0.33,
        0.58,
        0.50,
        0.13,
        f"Cohort A (Primary Admission-Day Candidate)\n"
        f"N = {ca['n_records']} | r28=1: {ca['positive_count']} ({ca['positive_prevalence']*100:.1f}%) | "
        f"Reconciled Deaths Retained: {ca['in_hospital_death_count']}",
        "#E8F6F0",
        edgecolor=PALETTE["green"],
        fontsize=8.6,
        fontweight="bold",
    )
    ax.annotate("", xy=(0.33, 0.65), xytext=(0.33, 0.845), arrowprops=dict(arrowstyle="->", lw=1.3, color="#222222"))

    _draw_box(
        ax,
        0.78,
        0.44,
        0.40,
        0.11,
        f"Cohort B Mortality Sensitivity (n = {n_08a + n_08b})\n"
        f"EX-08A outcome=='Dead': -{n_08a} | EX-08B Dest=='Died' only: -{n_08b}",
        "#FEF9E7",
        edgecolor=PALETTE["orange"],
        fontsize=7.9,
    )
    ax.annotate("", xy=(0.57, 0.44), xytext=(0.33, 0.44), arrowprops=dict(arrowstyle="->", lw=1.2, color="#333333"))

    _draw_box(
        ax,
        0.33,
        0.33,
        0.50,
        0.11,
        f"Cohort B (Discharge-Alive Sensitivity)\n"
        f"N = {cb['n_records']} | r28=1: {cb['positive_count']} ({cb['positive_prevalence']*100:.1f}%)",
        "#EEF6FB",
        edgecolor=PALETTE["sky"],
        fontsize=8.6,
        fontweight="bold",
    )
    ax.annotate("", xy=(0.33, 0.39), xytext=(0.33, 0.51), arrowprops=dict(arrowstyle="->", lw=1.3, color="#222222"))

    _draw_box(
        ax,
        0.78,
        0.20,
        0.40,
        0.12,
        f"Cohort C Non-Routine Sensitivity (n = {n_09 + n_10a + n_10b})\n"
        f"EX-09 DAMA: -{n_09} | EX-10A Transfer: -{n_10a} | EX-10B Unknown/Other: -{n_10b}",
        "#FEF9E7",
        edgecolor=PALETTE["orange"],
        fontsize=7.8,
    )
    ax.annotate("", xy=(0.57, 0.20), xytext=(0.33, 0.20), arrowprops=dict(arrowstyle="->", lw=1.2, color="#333333"))

    _draw_box(
        ax,
        0.33,
        0.09,
        0.50,
        0.11,
        f"Cohort C (Routine-Home-Discharge Sensitivity)\n"
        f"N = {cc['n_records']} | r28=1: {cc['positive_count']} ({cc['positive_prevalence']*100:.1f}%)",
        "#F5EEF8",
        edgecolor=PALETTE["purple"],
        fontsize=8.6,
        fontweight="bold",
    )
    ax.annotate("", xy=(0.33, 0.15), xytext=(0.33, 0.27), arrowprops=dict(arrowstyle="->", lw=1.3, color="#222222"))

    ax.set_title("Step 03 Cohort Construction & Reconciled Disposition Attrition Flow", pad=10)
    return _save_figure(fig, "fig_01_cohort_flow_diagram", figures_dir, dpi, formats, is_synthetic)


def _plot_cohort_size_comparison(
    payload: dict[str, Any],
    figures_dir: Path,
    dpi: int,
    formats: tuple[str, ...],
    is_synthetic: bool,
) -> list[Path]:
    """Figure 2: Candidate cohort size comparison (positive vs negative vs excluded)."""
    comps = payload["cohort_comparison"]
    n_init = payload["exclusion_log"][0]["n_evaluated"] if payload["exclusion_log"] else 0

    labels = [c["cohort_label"].split(" — ")[0] + "\n(" + c["role"].replace("_", " ").lower() + ")" for c in comps]
    pos_vals = np.array([c["positive_count"] for c in comps], dtype=float)
    neg_vals = np.array([c["negative_count"] for c in comps], dtype=float)
    exc_vals = np.array([max(0, n_init - c["n_records"]) for c in comps], dtype=float)

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    ax.bar(x, neg_vals, label="Retained Negative (r28 = 0)", color=PALETTE["blue"], edgecolor="#222222")
    ax.bar(x, pos_vals, bottom=neg_vals, label="Retained Positive (r28 = 1)", color=PALETTE["vermillion"], edgecolor="#222222")
    ax.bar(
        x,
        exc_vals,
        bottom=neg_vals + pos_vals,
        label="Excluded Relative to Initial Table",
        color="#E0E4E8",
        edgecolor="#555555",
        hatch="//",
    )

    for idx, c in enumerate(comps):
        ax.text(
            idx,
            c["n_records"] + max(1.0, n_init * 0.015),
            f"Retained N = {c['n_records']}/{n_init}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Number of Records (count)")
    ax.set_ylim(0, max(n_init * 1.15, 10))
    ax.set_title(f"Candidate Cohort Sizes vs Initial Population (N_initial = {n_init})")
    ax.legend(loc="upper right")
    return _save_figure(fig, "fig_02_candidate_cohort_size_comparison", figures_dir, dpi, formats, is_synthetic)


def _plot_outcome_prevalence_by_cohort(
    payload: dict[str, Any],
    figures_dir: Path,
    dpi: int,
    formats: tuple[str, ...],
    is_synthetic: bool,
) -> list[Path]:
    """Figure 3: Dataset-defined 28-day readmission prevalence with 95% Wilson CI by cohort."""
    comps = payload["cohort_comparison"]
    labels = [f"{c['cohort_key']}\n(n = {c['positive_count']}/{c['n_records']})" for c in comps]
    pcts = [float(c["positive_prevalence"]) * 100.0 for c in comps]
    err_low = [
        max(0.0, p - float(c["wilson_ci_95_lower"]) * 100.0) if c["wilson_ci_95_lower"] is not None else 0.0
        for p, c in zip(pcts, comps)
    ]
    err_high = [
        max(0.0, float(c["wilson_ci_95_upper"]) * 100.0 - p) if c["wilson_ci_95_upper"] is not None else 0.0
        for p, c in zip(pcts, comps)
    ]

    colors = [PALETTE["green"], PALETTE["sky"], PALETTE["purple"]]
    y_pos = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9.0, 4.5))
    bars = ax.barh(y_pos, pcts, color=colors[: len(labels)], edgecolor="#222222", linewidth=0.6)
    ax.errorbar(pcts, y_pos, xerr=[err_low, err_high], fmt="none", ecolor="#111111", elinewidth=1.3, capsize=4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    max_x = max([p + eh for p, eh in zip(pcts, err_high)] + [15.0])
    ax.set_xlim(0, min(105.0, max_x * 1.45))
    ax.set_xlabel("Dataset-Defined 28-Day Readmission Prevalence (% with 95% Wilson CI)")
    for bar, p_val, eh, c in zip(bars, pcts, err_high, comps):
        ci_txt = (
            f"[{c['wilson_ci_95_lower']*100:.1f}%, {c['wilson_ci_95_upper']*100:.1f}%]"
            if c["wilson_ci_95_lower"] is not None and c["wilson_ci_95_upper"] is not None
            else "[N/A]"
        )
        ax.text(
            p_val + eh + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{p_val:.2f}% {ci_txt}",
            va="center",
            fontsize=8.5,
        )
    ax.set_title("Primary Endpoint Prevalence Across Candidate & Sensitivity Cohorts")
    return _save_figure(fig, "fig_03_outcome_prevalence_by_cohort", figures_dir, dpi, formats, is_synthetic)


def _plot_clinical_category_distribution(
    payload: dict[str, Any],
    figures_dir: Path,
    dpi: int,
    formats: tuple[str, ...],
    is_synthetic: bool,
) -> list[Path]:
    """Figure 4: Clinical feature counts across populated categories."""
    inv_rows = payload["inventory_dicts"]
    counts = Counter(r["clinical_category"] for r in inv_rows)
    items = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]))

    fig, ax = plt.subplots(figsize=(9.5, max(4.8, 0.35 * max(len(items), 4))))
    if items:
        labels = [k for k, _ in items]
        vals = [v for _, v in items]
        y_pos = np.arange(len(labels))
        bars = ax.barh(y_pos, vals, color=PALETTE["blue"], edgecolor="#222222", linewidth=0.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Number of Audited Columns (count)")
        for bar, val in zip(bars, vals):
            ax.text(val + 0.15, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=8)
    ax.set_title(f"Clinical Feature Category Distribution (p = {len(inv_rows)} columns in dat.csv)")
    return _save_figure(fig, "fig_04_clinical_feature_category_distribution", figures_dir, dpi, formats, is_synthetic)


def _plot_feature_eligibility_distribution(
    payload: dict[str, Any],
    figures_dir: Path,
    dpi: int,
    formats: tuple[str, ...],
    is_synthetic: bool,
) -> list[Path]:
    """Figure 5: Variable counts across the 10 principal Step 03 eligibility statuses."""
    inv_rows = payload["inventory_dicts"]
    counts = Counter(r["final_eligibility_recommendation"] for r in inv_rows)
    statuses = list(reversed(VALID_ELIGIBILITY_STATUSES))
    vals = [counts.get(s, 0) for s in statuses]

    def _color_for(st: str) -> str:
        if st == "ELIGIBLE_CONFIRMED":
            return PALETTE["green"]
        if st == "ELIGIBLE_CONDITIONAL":
            return PALETTE["sky"]
        if st.startswith("HOLD_"):
            return PALETTE["orange"]
        return PALETTE["vermillion"]

    colors = [_color_for(s) for s in statuses]
    y_pos = np.arange(len(statuses))
    fig, ax = plt.subplots(figsize=(9.8, 5.2))
    bars = ax.barh(y_pos, vals, color=colors, edgecolor="#222222", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(statuses)
    ax.set_xlabel("Number of Audited Columns (count)")
    ax.set_xlim(0, max(vals + [3]) * 1.2)
    for bar, val in zip(bars, vals):
        ax.text(val + 0.2, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=8.5)
    ax.set_title(f"Feature Eligibility Status Distribution (p = {len(inv_rows)} audited variables)")
    return _save_figure(fig, "fig_05_feature_eligibility_distribution", figures_dir, dpi, formats, is_synthetic)


def _plot_feature_exclusion_reasons(
    payload: dict[str, Any],
    figures_dir: Path,
    dpi: int,
    formats: tuple[str, ...],
    is_synthetic: bool,
) -> list[Path]:
    """Figure 6: Breakdown of non-admitted columns by exclusion and hold status."""
    inv_rows = payload["inventory_dicts"]
    non_admitted = [
        r
        for r in inv_rows
        if r["final_eligibility_recommendation"] not in {"ELIGIBLE_CONFIRMED", "ELIGIBLE_CONDITIONAL"}
    ]
    counts = Counter(r["final_eligibility_recommendation"] for r in non_admitted)
    items = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]))

    fig, ax = plt.subplots(figsize=(9.5, max(4.2, 0.45 * max(len(items), 3))))
    if items:
        labels = [k for k, _ in items]
        vals = [v for _, v in items]
        colors = [
            PALETTE["orange"] if k.startswith("HOLD_") else PALETTE["vermillion"] for k in labels
        ]
        y_pos = np.arange(len(labels))
        bars = ax.barh(y_pos, vals, color=colors, edgecolor="#222222", linewidth=0.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Number of Excluded or Held Variables (count)")
        for bar, val in zip(bars, vals):
            ax.text(val + 0.15, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=8.5)
    ax.set_title(f"Feature Exclusion & Hold Mechanisms (n = {len(non_admitted)} non-admitted columns)")
    return _save_figure(fig, "fig_06_feature_exclusion_reasons", figures_dir, dpi, formats, is_synthetic)


def _plot_prediction_horizon_timeline(
    payload: dict[str, Any],
    figures_dir: Path,
    dpi: int,
    formats: tuple[str, ...],
    is_synthetic: bool,
) -> list[Path]:
    """Figure 7: Four separated temporal concepts (Prediction Time, Assessment Window, Origin, 28d Horizon)."""
    fig, ax = plt.subplots(figsize=(10.8, 5.2))
    ax.set_xlim(-2, 40)
    ax.set_ylim(0, 5.2)

    ax.axhline(0.7, color="#222222", linewidth=1.2)
    for tick_x, lbl in [
        (0, "Adm\nDay 1 Start"),
        (1, "End Day 1\n(Baseline)"),
        (7, "Variable\nDischarge (LOS)"),
        (28, "Day 28"),
        (35, "Day 28+\nPost-Disch"),
    ]:
        ax.plot([tick_x, tick_x], [0.55, 0.85], color="#222222", linewidth=1.2)
        ax.text(tick_x, 0.30, lbl, ha="center", va="top", fontsize=8)

    # Track 1: FS-A minimal baseline
    ax.barh(4.3, 1.5, left=-1.5, height=0.45, color=PALETTE["sky"], edgecolor="#222222")
    ax.text(0.5, 4.3, "1. FS-A Minimal Baseline: Pre-Admission History & Front Sheet", va="center", fontsize=8.3)

    # Track 2: FS-B Assessment Window & Prediction Time
    ax.barh(3.6, 2.5, left=-1.5, height=0.45, color=PALETTE["green"], edgecolor="#222222")
    ax.text(1.5, 3.6, "2. FS-B Assessment Window (Admission Day / Day 1 Labs) -> Prediction Time", va="center", fontsize=8.3, fontweight="bold")

    # Track 3: Admission-origin hypothesis
    ax.barh(2.6, 28.0, left=0.0, height=0.45, color=PALETTE["blue"], alpha=0.85, edgecolor="#222222")
    ax.text(14.0, 2.6, "3A. Origin Hypothesis 1 (Admission): 0 <= T_readm <= 28 days", ha="center", va="center", color="white", fontsize=8.3, fontweight="bold")

    # Track 4: Discharge-origin hypothesis
    ax.barh(1.8, 28.0, left=7.0, height=0.45, color=PALETTE["purple"], alpha=0.85, edgecolor="#222222")
    ax.text(21.0, 1.8, "3B. Origin Hypothesis 2 (Discharge): 0 <= T_readm - LOS <= 28 days", ha="center", va="center", color="white", fontsize=8.3, fontweight="bold")

    # Track 5: 28-day horizon callout
    ax.text(14.0, 1.15, "4. Observation Horizon: 28 Days (Dataset-Defined; Retrospective Prognostic Setting)", ha="center", va="center", fontsize=8.5, fontweight="bold", color=PALETTE["dark"])

    ax.set_yticks([])
    ax.set_xlabel("Clinical Timeline Relative to Hospital Admission (schematic calendar days; sub-day hours unavailable)")
    ax.set_title("4-Concept Temporal Separation: Prediction Time, Assessment Window, Origin & 28-Day Horizon")
    ax.grid(False)
    return _save_figure(fig, "fig_07_prediction_time_and_horizon_timeline", figures_dir, dpi, formats, is_synthetic)


def _plot_availability_timing_summary(
    payload: dict[str, Any],
    figures_dir: Path,
    dpi: int,
    formats: tuple[str, ...],
    is_synthetic: bool,
) -> list[Path]:
    """Figure 8: Variable counts across the 8 publication measurement-timing windows."""
    inv_rows = payload["inventory_dicts"]
    counts = Counter(r["publication_timing_window"] for r in inv_rows)
    windows = list(reversed(TIMING_WINDOWS_8))
    vals = [counts.get(w, 0) for w in windows]

    color_map = {
        "PRE_ADMISSION_HISTORY": PALETTE["sky"],
        "ADMISSION_BASELINE": PALETTE["sky"],
        "ADMISSION_DAY_MEASUREMENT": PALETTE["green"],
        "DAY_ONE_LABORATORY": PALETTE["green"],
        "IN_HOSPITAL_UNSPECIFIED": PALETTE["orange"],
        "AT_DISCHARGE": PALETTE["vermillion"],
        "POST_DISCHARGE": PALETTE["vermillion"],
        "UNRESOLVED_TIMING": PALETTE["grey"],
    }
    colors = [color_map.get(w, PALETTE["grey"]) for w in windows]

    y_pos = np.arange(len(windows))
    fig, ax = plt.subplots(figsize=(9.8, 4.8))
    bars = ax.barh(y_pos, vals, color=colors, edgecolor="#222222", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(windows)
    ax.set_xlabel("Number of Audited Variables (count)")
    ax.set_xlim(0, max(vals + [3]) * 1.2)
    for bar, val in zip(bars, vals):
        ax.text(val + 0.2, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=8.5)
    ax.set_title(f"Publication-Supported Measurement Timing Windows (p = {len(inv_rows)} variables)")
    return _save_figure(fig, "fig_08_feature_availability_timing_summary", figures_dir, dpi, formats, is_synthetic)


def generate_phase_03_figures(
    *,
    payload: dict[str, Any],
    figures_dir: Path,
    dpi: int = 300,
    formats: tuple[str, ...] = ("png", "svg"),
    logger: RestrictedSafeLogger | None = None,
) -> list[Path]:
    """Generate all 8 required Phase 03 figures in PNG (>=300 DPI) and vector SVG."""
    _configure_style()
    is_synthetic = payload["governance"]["data_mode"] == "synthetic"

    outputs: list[Path] = []
    outputs.extend(_plot_cohort_flow_diagram(payload, figures_dir, dpi, formats, is_synthetic))
    outputs.extend(_plot_cohort_size_comparison(payload, figures_dir, dpi, formats, is_synthetic))
    outputs.extend(_plot_outcome_prevalence_by_cohort(payload, figures_dir, dpi, formats, is_synthetic))
    outputs.extend(_plot_clinical_category_distribution(payload, figures_dir, dpi, formats, is_synthetic))
    outputs.extend(_plot_feature_eligibility_distribution(payload, figures_dir, dpi, formats, is_synthetic))
    outputs.extend(_plot_feature_exclusion_reasons(payload, figures_dir, dpi, formats, is_synthetic))
    outputs.extend(_plot_prediction_horizon_timeline(payload, figures_dir, dpi, formats, is_synthetic))
    outputs.extend(_plot_availability_timing_summary(payload, figures_dir, dpi, formats, is_synthetic))

    if logger is not None:
        logger.info("STAGE", f"Stage M figures generated: {len(outputs)} figure files in {figures_dir.name}.")
    return outputs
