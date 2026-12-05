"""Experiment E10: Paired bootstrap model comparisons with exploratory multiplicity adjustment."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from wp03.bootstrap import evaluate_paired_bootstrap
from wp03.io_utils import write_json

FAVORABLE_DIRECTION = {
    "average_precision": "higher_favors_A",
    "auroc": "higher_favors_A",
    "brier": "lower_favors_A",
    "log_loss": "lower_favors_A",
}


def holm_bonferroni_adjust(p_values: list[float | None]) -> list[float | None]:
    """Apply step-down Holm-Bonferroni adjustment while preserving None positions."""
    valid_indexed = [(idx, float(p)) for idx, p in enumerate(p_values) if p is not None and np.isfinite(p)]
    adjusted: list[float | None] = [None] * len(p_values)
    m = len(valid_indexed)
    if m == 0:
        return adjusted
    valid_indexed.sort(key=lambda item: item[1])
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(valid_indexed):
        cand = min(1.0, p_val * (m - rank))
        running_max = max(running_max, cand)
        adjusted[orig_idx] = running_max
    return adjusted


def _paired_diff_summary(
    point_a: float,
    point_b: float,
    arr_a: np.ndarray,
    arr_b: np.ndarray,
    confidence_level: float,
    metric: str,
) -> dict[str, Any]:
    diff_point = float(point_a - point_b)
    mask = np.isfinite(arr_a) & np.isfinite(arr_b)
    diff_boot = (arr_a - arr_b)[mask]
    n_valid = int(len(diff_boot))
    n_total = int(len(arr_a))
    alpha = 1.0 - confidence_level
    q_low, q_high = 100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)

    if n_valid >= 2:
        ci_lo, ci_hi = np.percentile(diff_boot, [q_low, q_high])
        boot_se = float(np.std(diff_boot, ddof=1))
        boot_mean = float(np.mean(diff_boot))
        p_le = float((np.sum(diff_boot <= 0.0) + 1.0) / (n_valid + 1.0))
        p_ge = float((np.sum(diff_boot >= 0.0) + 1.0) / (n_valid + 1.0))
        p_expl = float(min(1.0, 2.0 * min(p_le, p_ge)))
        ci_excl_zero = bool((ci_lo > 0.0) or (ci_hi < 0.0))
    else:
        ci_lo, ci_hi, boot_se, boot_mean, p_expl, ci_excl_zero = (
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            False,
        )

    return {
        "metric": metric,
        "favorable_direction": FAVORABLE_DIRECTION[metric],
        "point_a": float(point_a),
        "point_b": float(point_b),
        "point_diff": diff_point,
        "bootstrap_mean_diff": boot_mean if np.isfinite(boot_mean) else None,
        "bootstrap_se": boot_se if np.isfinite(boot_se) else None,
        "ci_lower": float(ci_lo) if np.isfinite(ci_lo) else None,
        "ci_upper": float(ci_hi) if np.isfinite(ci_hi) else None,
        "ci_excludes_zero": ci_excl_zero,
        "exploratory_p_value": p_expl if np.isfinite(p_expl) else None,
        "n_valid_replicates": n_valid,
        "n_invalid_replicates": int(n_total - n_valid),
    }


def run_e10_paired_comparisons(
    candidate_artifacts: dict[str, dict[str, Any]],
    calibrated_probs: dict[str, dict[str, np.ndarray]],
    e08_result: dict[str, Any],
    config: dict[str, Any],
    output_dir: Path,
    mode: str,
) -> dict[str, Any]:
    """Run Experiment E10 paired comparisons across uncalibrated and nested calibrated probabilities."""
    comp_cfg = config["paired_comparisons"]
    boot_cfg = config["bootstrap"]
    cal_cfg = config["calibration"]

    primary_pairs = [tuple(p) for p in comp_cfg["primary_reference_pairs"]]
    supp_pairs = [tuple(p) for p in comp_cfg["supplementary_pairs"]]
    all_pairs = primary_pairs + supp_pairs
    metrics_list = list(comp_cfg["metrics"])
    conf_level = float(boot_cfg["confidence_level"])
    eps_ll = float(cal_cfg["log_loss_eps"])
    indices = e08_result["bootstrap_indices"]

    ordered_ids = [c["candidate_id"] for c in config["preserved_candidates"]]
    y = candidate_artifacts[ordered_ids[0]]["oof_df"]["y"].to_numpy(dtype=int)

    # Evaluate shared bootstrap arrays for nested calibrated probabilities as well as uncalibrated.
    state_evals: dict[str, dict[str, Any]] = {}
    state_evals["uncalibrated"] = {
        "summaries": e08_result["summary"]["candidates"],
        "arrays": e08_result["bootstrap_arrays"],
    }
    for state_key in ("nested_sigmoid", "nested_isotonic"):
        prob_map = {cid: calibrated_probs[cid][state_key] for cid in ordered_ids}
        boot = evaluate_paired_bootstrap(
            y,
            prob_map,
            indices,
            confidence_level=conf_level,
            eps=eps_ll,
            sparse_event_warning_threshold=int(boot_cfg["sparse_event_warning_threshold"]),
        )
        state_evals[state_key] = {
            "summaries": boot["summaries"],
            "arrays": boot["arrays"],
        }

    comparison_rows: list[dict[str, Any]] = []
    for state_key in ("uncalibrated", "nested_sigmoid", "nested_isotonic"):
        summaries = state_evals[state_key]["summaries"]
        arrays = state_evals[state_key]["arrays"]

        for metric in metrics_list:
            per_metric_records: list[dict[str, Any]] = []
            for idx_pair, (cand_a, cand_b) in enumerate(all_pairs):
                is_primary = (cand_a, cand_b) in primary_pairs
                pt_a = summaries[cand_a]["point_metrics"][metric]
                pt_b = summaries[cand_b]["point_metrics"][metric]
                diff_info = _paired_diff_summary(
                    pt_a,
                    pt_b,
                    arrays[cand_a][metric],
                    arrays[cand_b][metric],
                    conf_level,
                    metric,
                )
                per_metric_records.append(
                    {
                        "state_key": state_key,
                        "pair_id": f"{cand_a}_vs_{cand_b}",
                        "candidate_a": cand_a,
                        "candidate_b": cand_b,
                        "pair_group": "primary_reference" if is_primary else "supplementary",
                        "is_primary_reference": is_primary,
                        "evidence_level": "exploratory_post_selection_bias",
                        "confirmatory_claim_permitted": False,
                        "ci_type": "conditional_oof_paired_bootstrap_ci",
                        **diff_info,
                    }
                )

            primary_p = [
                r["exploratory_p_value"] if r["is_primary_reference"] else None
                for r in per_metric_records
            ]
            # Adjust strictly within the 4 primary reference pairs, and also across all 6 pairs.
            primary_only_indices = [i for i, r in enumerate(per_metric_records) if r["is_primary_reference"]]
            prim_adj_sub = holm_bonferroni_adjust([per_metric_records[i]["exploratory_p_value"] for i in primary_only_indices])
            all_adj = holm_bonferroni_adjust([r["exploratory_p_value"] for r in per_metric_records])

            for i, rec in enumerate(per_metric_records):
                rec["exploratory_p_holm_all6"] = all_adj[i]
                rec["exploratory_p_holm_primary4"] = None
            for pos, orig_idx in enumerate(primary_only_indices):
                per_metric_records[orig_idx]["exploratory_p_holm_primary4"] = prim_adj_sub[pos]

            comparison_rows.extend(per_metric_records)

    doc = {
        "experiment": "E10_paired_model_comparisons",
        "data_mode": mode,
        "confidence_level": conf_level,
        "n_bootstrap_replicates": int(indices.shape[0]),
        "multiplicity_method": comp_cfg["multiplicity_method"],
        "methodological_warning": (
            "All four candidates were shortlisted after inspecting outer WP02 development results, and C01-C04 "
            "reflect different tiers of internal tuning and feature selection. Paired bootstrap intervals and "
            "Holm-adjusted p-values are strictly exploratory and cannot be interpreted as confirmatory hypothesis tests. "
            "Overlapping or non-overlapping marginal CIs are never used as substitutes for paired difference intervals."
        ),
        "comparisons": comparison_rows,
    }
    write_json(output_dir / "paired_comparisons" / "e10_paired_comparisons.json", doc)
    return doc
