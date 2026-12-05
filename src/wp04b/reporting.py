"""Aggregate reporting for the pre-holdout revision and the one-shot evaluation."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from wp03.bootstrap import evaluate_paired_bootstrap, generate_paired_bootstrap_indices
from wp03.calibration import compute_calibration_intercept_and_slope
from wp03.comparison import _paired_diff_summary
from wp03.decision_curve import compute_net_benefit_curve
from wp03.io_utils import data_source_label, write_csv_atomic
from wp04b.inputs import BASELINE, CANDIDATES, STATES, VERSION

METRICS = ("average_precision", "auroc", "brier", "log_loss")
DEVELOPMENT_SCOPE = "development_oof"
HOLDOUT_SCOPE = "final_holdout"
FINAL_SIGMOID = "development_oof_sigmoid"
HOLDOUT_STATES = ("uncalibrated", FINAL_SIGMOID)
CONDITIONAL = "Patient-stratified percentile intervals conditional on fixed predictions and observed class counts."


def model_key(candidate, state, version=VERSION):
    return (version, candidate, state)


def comparison_plan(scope):
    """Prespecify ordered A-minus-B comparisons."""
    pairs = []
    if scope == DEVELOPMENT_SCOPE:
        pairs.extend(("timing_revision", model_key(cid, state), model_key(cid, state, "v1.0"))
                     for cid in CANDIDATES for state in STATES)
    versions = ("v1.0", VERSION) if scope == DEVELOPMENT_SCOPE else (VERSION,)
    states = STATES if scope == DEVELOPMENT_SCOPE else HOLDOUT_STATES
    for version in versions:
        pairs.extend(("feature_efficiency", model_key("C03", state, version), model_key("C01", state, version))
                     for state in states)
        pairs.extend(("calibration", model_key(cid, states[1], version), model_key(cid, states[0], version))
                     for cid in CANDIDATES)
    if scope == HOLDOUT_SCOPE:
        pairs.extend(("methodological_comparator", model_key(cid, FINAL_SIGMOID), model_key("C01", FINAL_SIGMOID))
                     for cid in ("C02", "C04"))
        pairs.extend(("prevalence_reference", model_key(cid, state), model_key(BASELINE, "constant"))
                     for cid in CANDIDATES for state in HOLDOUT_STATES)
    return pairs


def interval(values, confidence):
    ends = np.percentile(values, [50 * (1 - confidence), 50 * (1 + confidence)])
    return float(ends[0]), float(ends[1])


def summarize_predictions(y, probabilities, predictor_info, mode, scope, bootstrap):
    indices = generate_paired_bootstrap_indices(
        y, n_replicates=bootstrap["replicates"], seed=bootstrap["seed"], stratified=True,
    )
    confidence = bootstrap["confidence"]
    result = evaluate_paired_bootstrap(y, probabilities, indices, confidence_level=confidence)
    meta = {"evaluation_scope": scope, "data_source": data_source_label(mode)}
    baseline = model_key(BASELINE, "constant")
    rows = []
    for key, summary in result["summaries"].items():
        version, cid, state = key
        pt = summary["point_metrics"]
        cal = compute_calibration_intercept_and_slope(y, probabilities[key])
        if np.isfinite(cal["calibration_slope"]) and np.isclose(abs(cal["calibration_slope"]), 20):
            cal["slope_status"] = "estimate_at_optimization_bound"
        row = {
            **meta, "feature_set_version": version, "candidate": cid, "prediction_state": state,
            "n": len(y), "events": int(y.sum()), **predictor_info[key],
            **{metric: pt[metric] for metric in METRICS},
            **{k: cal[k] for k in ("calibration_intercept", "calibration_slope", "slope_status")},
        }
        for metric in METRICS:
            ci = summary["bootstrap_cis"][metric]
            row[metric + "_lower"] = ci["ci_lower"]
            row[metric + "_upper"] = ci["ci_upper"]
        if scope == HOLDOUT_SCOPE:
            ref_brier = result["summaries"][baseline]["point_metrics"]["brier"]
            skill = 1 - result["arrays"][key]["brier"] / result["arrays"][baseline]["brier"]
            lo, hi = interval(skill, confidence)
            row.update(brier_skill_vs_development_prevalence=1 - pt["brier"] / ref_brier,
                       brier_skill_lower=lo, brier_skill_upper=hi)
        rows.append(row)

    comparisons = []
    for group, a, b in comparison_plan(scope):
        for metric in METRICS:
            diff = _paired_diff_summary(
                result["summaries"][a]["point_metrics"][metric], result["summaries"][b]["point_metrics"][metric],
                result["arrays"][a][metric], result["arrays"][b][metric], confidence, metric,
            )
            comparisons.append({
                **meta, "comparison": group,
                **{k + "_a": v for k, v in zip(("version", "candidate", "state"), a)},
                **{k + "_b": v for k, v in zip(("version", "candidate", "state"), b)},
                **{k: diff[k] for k in ("metric", "favorable_direction", "point_diff", "ci_lower", "ci_upper",
                                        "n_valid_replicates")},
                "ci_status": "directional_exploratory" if diff["ci_excludes_zero"] else "includes_zero_inconclusive",
            })
    return pd.DataFrame(rows), pd.DataFrame(comparisons), indices


def summarize_selections(recipes, allowlist_count):
    selected = [set(r["selected"]) for r in recipes.values()]
    jaccard = [len(a & b) / len(a | b) for a, b in itertools.combinations(selected, 2)]
    return {
        "eligible_predictors": allowlist_count,
        "mean_outer_fold_predictors": float(np.mean([len(s) for s in selected])),
        "mean_outer_fold_jaccard": float(np.mean(jaccard)),
    }


def threshold_table(y, probabilities, thresholds, indices, confidence, mode):
    rows = []
    baseline = probabilities[model_key(BASELINE, "constant")]
    for key, predictions in probabilities.items():
        _, cid, state = key
        specifications = [(f"fixed_{t:g}", t) for t in thresholds["fixed"]]
        if cid != BASELINE:
            specifications.extend(thresholds["development_oof"][cid][state].items())
        for rule, value in specifications:
            summary = compute_net_benefit_curve(y, predictions, np.array([value])).iloc[0]
            patient_nb = np.where(y == 1, 1.0, -value / (1 - value))
            delta = ((predictions >= value).astype(int) - (baseline >= value)) * patient_nb
            diff = float(delta.mean())
            lo, hi = interval(delta[indices].mean(axis=1), confidence)
            rows.append({
                "evaluation_scope": HOLDOUT_SCOPE, "data_source": data_source_label(mode),
                "candidate": cid, "prediction_state": state, "threshold_rule": rule, "threshold": value,
                "net_benefit": summary["net_benefit_model"],
                "net_benefit_treat_all": summary["net_benefit_treat_all"],
                "net_benefit_treat_none": summary["net_benefit_treat_none"],
                "net_benefit_difference_vs_development_prevalence": diff,
                "paired_lower": lo, "paired_upper": hi,
            })
    return pd.DataFrame(rows)


def plot_holdout(metrics: pd.DataFrame, comparisons: pd.DataFrame, out: Path, mode: str):
    """Plot aggregate confidence intervals without publishing prediction ranks or per-patient values."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = metrics[metrics["prediction_state"].isin([FINAL_SIGMOID, "constant"])]
    labels = ["Development prevalence" if c == BASELINE else c for c in selected["candidate"]]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.4), layout="constrained", sharey=True)
    for ax, metric, title in zip(axes, ("average_precision", "brier"), ("Average precision", "Brier score")):
        ys = np.arange(len(labels))
        ax.hlines(ys, selected[metric + "_lower"], selected[metric + "_upper"], color="#2f6176", lw=2)
        ax.scatter(selected[metric], ys, color="#163d4e", s=32, zorder=3)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_yticks(ys, labels)
        ax.grid(axis="x", alpha=0.28)
        ax.spines[["top", "right", "left"]].set_visible(False)
        lower, upper = ax.get_xlim()
        if upper - lower < 0.01:
            center = np.clip((lower + upper) / 2, 0.005, 0.995)
            ax.set_xlim(center - 0.005, center + 0.005)
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    axes[0].invert_yaxis()
    label = "Synthetic final-holdout fixture" if mode == "synthetic" else "Final holdout"
    n, events = int(selected.iloc[0]["n"]), int(selected.iloc[0]["events"])
    fig.suptitle(f"{label} | {events} events among {n} patients\nSigmoid-calibrated models and prevalence reference",
                 x=0.02, ha="left", fontsize=12, fontweight="bold")
    for fmt in ("png", "svg"):
        fig.savefig(out / f"holdout_performance.{fmt}", dpi=300)
    plt.close(fig)

    rows = comparisons[(comparisons.metric == "average_precision") &
                       (comparisons.state_a == FINAL_SIGMOID) &
                       (comparisons.comparison != "calibration")]
    fig, ax = plt.subplots(figsize=(8, 5.3), layout="constrained")
    ys = np.arange(len(rows))
    names = [f"{a} minus {'prevalence' if b == BASELINE else b}"
             for a, b in zip(rows.candidate_a, rows.candidate_b)]
    ax.hlines(ys, rows.ci_lower, rows.ci_upper, color="#2f6176", lw=2)
    ax.scatter(rows.point_diff, ys, color="#163d4e", s=32, zorder=3)
    ax.set_yticks(ys, names)
    ax.invert_yaxis()
    ax.axvline(0, color="#707070", linestyle="--", lw=1)
    ax.set_xlabel("Average precision difference (95% paired conditional CI)")
    ax.set_title(f"{label} | Paired model comparisons", loc="left", fontweight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    for fmt in ("png", "svg"):
        fig.savefig(out / f"holdout_paired_ap.{fmt}", dpi=300)
    plt.close(fig)
