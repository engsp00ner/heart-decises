"""Experiment E11: Decision Curve Analysis (Net Benefit vs Treat-All and Treat-None)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wp03.io_utils import write_csv_atomic, write_json


def compute_net_benefit_curve(
    y: np.ndarray, p: np.ndarray, thresholds: np.ndarray
) -> pd.DataFrame:
    """Compute exact Vickers & Elkin Net Benefit and default baselines across thresholds."""
    y_arr = np.asarray(y, dtype=int)
    p_arr = np.asarray(p, dtype=float)
    thrs = np.asarray(thresholds, dtype=float)
    n = float(len(y_arr))
    prev = float(np.mean(y_arr))

    rows: list[dict[str, Any]] = []
    for pt in thrs:
        if pt <= 0.0 or pt >= 1.0:
            raise ValueError(f"Decision threshold must lie strictly in (0, 1); got {pt}")
        odds = pt / (1.0 - pt)
        pred = p_arr >= pt
        tp = float(np.sum(pred & (y_arr == 1)))
        fp = float(np.sum(pred & (y_arr == 0)))
        nb_model = (tp / n) - (fp / n) * odds
        nb_all = prev - (1.0 - prev) * odds
        nb_none = 0.0
        best_default = max(nb_all, nb_none)
        rows.append(
            {
                "threshold": float(pt),
                "prevalence": prev,
                "tp": int(tp),
                "fp": int(fp),
                "predicted_positive_rate": float((tp + fp) / n),
                "net_benefit_model": float(nb_model),
                "net_benefit_treat_all": float(nb_all),
                "net_benefit_treat_none": float(nb_none),
                "delta_nb_vs_treat_all": float(nb_model - nb_all),
                "delta_nb_vs_treat_none": float(nb_model - nb_none),
                "delta_nb_vs_best_default": float(nb_model - best_default),
                "positive_vs_best_default": bool(nb_model > best_default),
            }
        )
    return pd.DataFrame(rows)


def compute_dca_bootstrap_bands(
    y: np.ndarray,
    p: np.ndarray,
    thresholds: np.ndarray,
    bootstrap_indices: np.ndarray,
    confidence_level: float = 0.95,
) -> pd.DataFrame:
    """Compute paired bootstrap uncertainty bands for net benefit and incremental net benefit."""
    y_arr = np.asarray(y, dtype=int)
    p_arr = np.asarray(p, dtype=float)
    thrs = np.asarray(thresholds, dtype=float)
    alpha = 1.0 - confidence_level
    q_low, q_high = 100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)

    y_boot = y_arr[bootstrap_indices]
    p_boot = p_arr[bootstrap_indices]
    n = float(y_arr.shape[0])
    prev_boot = np.mean(y_boot, axis=1)

    band_rows: list[dict[str, Any]] = []
    for pt in thrs:
        odds = pt / (1.0 - pt)
        pred_boot = p_boot >= pt
        tp_boot = np.sum(pred_boot & (y_boot == 1), axis=1) / n
        fp_boot = np.sum(pred_boot & (y_boot == 0), axis=1) / n
        nb_model_b = tp_boot - fp_boot * odds
        nb_all_b = prev_boot - (1.0 - prev_boot) * odds
        best_def_b = np.maximum(nb_all_b, 0.0)

        d_all_b = nb_model_b - nb_all_b
        d_none_b = nb_model_b
        d_best_b = nb_model_b - best_def_b

        nb_lo, nb_hi = np.percentile(nb_model_b, [q_low, q_high])
        all_lo, all_hi = np.percentile(nb_all_b, [q_low, q_high])
        da_lo, da_hi = np.percentile(d_all_b, [q_low, q_high])
        dn_lo, dn_hi = np.percentile(d_none_b, [q_low, q_high])
        db_lo, db_hi = np.percentile(d_best_b, [q_low, q_high])

        band_rows.append(
            {
                "threshold": float(pt),
                "net_benefit_ci_lower": float(nb_lo),
                "net_benefit_ci_upper": float(nb_hi),
                "treat_all_ci_lower": float(all_lo),
                "treat_all_ci_upper": float(all_hi),
                "delta_nb_vs_treat_all_ci_lower": float(da_lo),
                "delta_nb_vs_treat_all_ci_upper": float(da_hi),
                "delta_nb_vs_treat_none_ci_lower": float(dn_lo),
                "delta_nb_vs_treat_none_ci_upper": float(dn_hi),
                "delta_nb_vs_best_default_ci_lower": float(db_lo),
                "delta_nb_vs_best_default_ci_upper": float(db_hi),
            }
        )
    return pd.DataFrame(band_rows)


def _format_threshold_ranges(thrs: list[float], step: float) -> list[list[float]]:
    if not thrs:
        return []
    thrs_sorted = sorted(thrs)
    ranges: list[list[float]] = []
    start = prev = thrs_sorted[0]
    for t in thrs_sorted[1:]:
        if abs((t - prev) - step) <= 1e-6:
            prev = t
        else:
            ranges.append([round(start, 4), round(prev, 4)])
            start = prev = t
    ranges.append([round(start, 4), round(prev, 4)])
    return ranges


def run_e11_decision_curves(
    candidate_artifacts: dict[str, dict[str, Any]],
    calibrated_probs: dict[str, dict[str, np.ndarray]],
    bootstrap_indices: np.ndarray,
    config: dict[str, Any],
    output_dir: Path,
    mode: str,
) -> dict[str, Any]:
    """Run Experiment E11 Decision Curve Analysis on uncalibrated and nested calibrated probabilities."""
    dca_cfg = config["decision_curve"]
    conf_level = float(config["bootstrap"]["confidence_level"])
    t_min = float(dca_cfg["threshold_min"])
    t_max = float(dca_cfg["threshold_max"])
    t_step = float(dca_cfg["threshold_step"])
    thresholds = np.round(np.arange(t_min, t_max + 1e-9, t_step), 4)

    ordered_ids = [c["candidate_id"] for c in config["preserved_candidates"]]
    y = candidate_artifacts[ordered_ids[0]]["oof_df"]["y"].to_numpy(dtype=int)

    frames: list[pd.DataFrame] = []
    region_summaries: list[dict[str, Any]] = []

    for cid in ordered_ids:
        exp_id = candidate_artifacts[cid]["spec"]["wp02_experiment_id"]
        for state_key in ("uncalibrated", "nested_sigmoid", "nested_isotonic"):
            p = calibrated_probs[cid][state_key]
            curve = compute_net_benefit_curve(y, p, thresholds)
            bands = compute_dca_bootstrap_bands(y, p, thresholds, bootstrap_indices, conf_level)
            merged = pd.merge(curve, bands, on="threshold", how="left")
            merged.insert(0, "candidate_id", cid)
            merged.insert(1, "wp02_experiment_id", exp_id)
            merged.insert(2, "state_key", state_key)
            merged["threshold_validity"] = dca_cfg["threshold_validity"]
            frames.append(merged)

            pos_thrs = merged.loc[merged["delta_nb_vs_best_default"] > 0.0, "threshold"].tolist()
            ci_pos_thrs = merged.loc[merged["delta_nb_vs_best_default_ci_lower"] > 0.0, "threshold"].tolist()
            best_row = merged.loc[merged["delta_nb_vs_best_default"].idxmax()]
            region_summaries.append(
                {
                    "candidate_id": cid,
                    "wp02_experiment_id": exp_id,
                    "state_key": state_key,
                    "n_thresholds_evaluated": int(len(merged)),
                    "n_thresholds_above_best_default": int(len(pos_thrs)),
                    "n_thresholds_ci_lower_above_best_default": int(len(ci_pos_thrs)),
                    "regions_of_possible_benefit": _format_threshold_ranges(pos_thrs, t_step),
                    "regions_of_ci_supported_benefit": _format_threshold_ranges(ci_pos_thrs, t_step),
                    "peak_delta_nb_vs_best_default": float(best_row["delta_nb_vs_best_default"]),
                    "peak_delta_nb_threshold": float(best_row["threshold"]),
                    "max_net_benefit": float(merged["net_benefit_model"].max()),
                }
            )

    grid_df = pd.concat(frames, ignore_index=True)
    write_csv_atomic(grid_df, output_dir / "decision_curves" / "e11_decision_curve_grid.csv")

    summary_doc = {
        "experiment": "E11_decision_curve_analysis",
        "data_mode": mode,
        "threshold_range_label": dca_cfg["threshold_range_label"],
        "threshold_validity": dca_cfg["threshold_validity"],
        "thresholds": [float(t) for t in thresholds],
        "anchor_thresholds": [float(t) for t in dca_cfg["summary_anchor_thresholds"]],
        "clinical_deployment_claim_permitted": False,
        "methodological_note": (
            "Threshold range [0.02, 0.30] is an exploratory prespecified grid surrounding expected cohort "
            "prevalence because no universally validated 28-day heart-failure readmission action threshold exists. "
            "Favorable net benefit on development OOF data does NOT establish clinical deployment readiness."
        ),
        "region_summaries": region_summaries,
    }
    write_json(output_dir / "decision_curves" / "e11_decision_curve_summary.json", summary_doc)
    return {"summary": summary_doc, "grid_df": grid_df}
