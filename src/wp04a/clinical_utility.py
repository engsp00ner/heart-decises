"""Experiment E19: Clinical utility, Vickers-Elkin DCA vs baselines, and out-of-sample Brier Skill Score."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from wp03.decision_curve import _format_threshold_ranges, compute_net_benefit_curve
from wp04a.io_utils import add_table_metadata, data_source_label, write_csv_atomic, write_json
from wp04a.robustness import compute_oof_prevalence_baseline


def compute_brier_skill_score_with_ci(
    y: np.ndarray,
    p_model: np.ndarray,
    p_reference: np.ndarray,
    boot_indices: np.ndarray,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Compute BSS = 1 - Brier_model / Brier_reference with paired bootstrap 95% CI."""
    y_arr = np.asarray(y, dtype=int)
    pm = np.asarray(p_model, dtype=float)
    pr = np.asarray(p_reference, dtype=float)
    b_model = float(brier_score_loss(y_arr, pm))
    b_ref = float(brier_score_loss(y_arr, pr))
    bss = float(1.0 - b_model / b_ref) if b_ref > 0 else np.nan

    n_rep = int(boot_indices.shape[0])
    bss_boot = np.empty(n_rep, dtype=float)
    db_boot = np.empty(n_rep, dtype=float)
    for b in range(n_rep):
        idx = boot_indices[b]
        yb = y_arr[idx]
        bm_b = float(np.mean((pm[idx] - yb) ** 2))
        br_b = float(np.mean((pr[idx] - yb) ** 2))
        bss_boot[b] = 1.0 - bm_b / br_b if br_b > 0 else np.nan
        db_boot[b] = bm_b - br_b

    alpha = 1.0 - confidence_level
    q_lo, q_hi = 100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)
    fin_bss = bss_boot[np.isfinite(bss_boot)]
    fin_db = db_boot[np.isfinite(db_boot)]
    bss_lo, bss_hi = (np.percentile(fin_bss, [q_lo, q_hi]) if len(fin_bss) >= 2 else (np.nan, np.nan))
    db_lo, db_hi = (np.percentile(fin_db, [q_lo, q_hi]) if len(fin_db) >= 2 else (np.nan, np.nan))
    return {
        "brier_model": b_model,
        "brier_reference": b_ref,
        "brier_skill_score": bss,
        "bss_ci_95_lower": float(bss_lo) if np.isfinite(bss_lo) else None,
        "bss_ci_95_upper": float(bss_hi) if np.isfinite(bss_hi) else None,
        "delta_brier_vs_ref": float(b_model - b_ref),
        "delta_brier_ci_95_lower": float(db_lo) if np.isfinite(db_lo) else None,
        "delta_brier_ci_95_upper": float(db_hi) if np.isfinite(db_hi) else None,
    }


def run_e19_clinical_utility(
    wp01_bundle: dict[str, Any],
    wp02_bundle: dict[str, Any],
    wp03_bundle: dict[str, Any],
    e16_result: dict[str, Any],
    config: dict[str, Any],
    output_dir: Path,
    mode: str,
) -> dict[str, Any]:
    """Run Experiment E19 clinical utility interpretation & OOF prevalence BSS comparison."""
    data_src = data_source_label(mode)
    dca_cfg = config["decision_curve"]
    conf_level = float(config["bootstrap"]["confidence_level"])
    ordered_ids = [c["candidate_id"] for c in config["preserved_candidates"]]
    oof_preds = wp03_bundle["oof_predictions"]
    boot_indices = wp03_bundle["boot_indices"]
    e11_grid = wp03_bundle["e11_grid_df"]
    t14 = wp03_bundle["t14_df"]

    y = oof_preds["C01"]["uncalibrated"]["y"].to_numpy(dtype=int)
    folds = oof_preds["C01"]["uncalibrated"]["fold"].to_numpy(dtype=int)
    p_oof_prev = compute_oof_prevalence_baseline(y, folds)
    in_sample_prev = float(np.mean(y))
    p_insample_prev = np.full(len(y), in_sample_prev, dtype=float)

    thresholds = np.round(
        np.arange(
            float(dca_cfg["threshold_min"]),
            float(dca_cfg["threshold_max"]) + 1e-9,
            float(dca_cfg["threshold_step"]),
        ),
        4,
    )
    prev_curve = compute_net_benefit_curve(y, p_oof_prev, thresholds)
    prev_nb_map = dict(zip(prev_curve["threshold"].round(4), prev_curve["net_benefit_model"]))

    # Sensitivity persistence across E16 cohort refits at prespecified anchor thresholds
    sens_check_thrs = [round(float(t), 4) for t in dca_cfg["sensitivity_check_thresholds"]]
    cohort_refits = e16_result.get("cohort_refits", {})

    rows: list[dict[str, Any]] = []
    candidate_summaries: dict[str, Any] = {}

    for cid in ordered_ids:
        wp03_rec_state = str(t14[t14["candidate_id"] == cid]["recommended_calibration_state"].iloc[0])
        candidate_summaries[cid] = {}
        for state_key in ("nested_sigmoid", "uncalibrated"):
            p_vec = oof_preds[cid][state_key]["p"].to_numpy(dtype=float)
            bss_oof = compute_brier_skill_score_with_ci(
                y, p_vec, p_oof_prev, boot_indices, confidence_level=conf_level
            )
            bss_in = float(1.0 - bss_oof["brier_model"] / brier_score_loss(y, p_insample_prev))

            sub_grid = e11_grid[
                (e11_grid["candidate_id"] == cid) & (e11_grid["state_key"] == state_key)
            ].copy()
            sub_grid["thr_round"] = sub_grid["threshold"].round(4)
            sub_grid["nb_oof_prev"] = [prev_nb_map.get(t, 0.0) for t in sub_grid["thr_round"]]
            sub_grid["best_default_incl_prev"] = np.maximum(
                sub_grid["net_benefit_treat_all"],
                np.maximum(sub_grid["net_benefit_treat_none"], sub_grid["nb_oof_prev"]),
            )
            sub_grid["delta_nb_vs_all_defaults"] = (
                sub_grid["net_benefit_model"] - sub_grid["best_default_incl_prev"]
            )

            pos_def = sub_grid.loc[sub_grid["delta_nb_vs_best_default"] > 0.0, "thr_round"].tolist()
            pos_all = sub_grid.loc[sub_grid["delta_nb_vs_all_defaults"] > 0.0, "thr_round"].tolist()
            ci_pos = sub_grid.loc[sub_grid["delta_nb_vs_best_default_ci_lower"] > 0.0, "thr_round"].tolist()
            no_ben = sub_grid.loc[sub_grid["delta_nb_vs_best_default"] <= 0.0, "thr_round"].tolist()

            peak_idx = sub_grid["delta_nb_vs_best_default"].idxmax()
            peak_row = sub_grid.loc[peak_idx]

            # Check whether benefit persists across sensitivity cohort refits
            sens_persist_count = 0
            sens_total_checked = 0
            if cid in {"C01", "C02", "C03"}:
                for c_key, refit_map in cohort_refits.items():
                    if cid in refit_map:
                        rdf = refit_map[cid]
                        p_col = "p_nested_sigmoid" if state_key == "nested_sigmoid" else "p_uncalibrated"
                        rcurve = compute_net_benefit_curve(
                            rdf["y"].to_numpy(dtype=int),
                            rdf[p_col].to_numpy(dtype=float),
                            np.array(sens_check_thrs),
                        )
                        sens_total_checked += 1
                        if bool((rcurve["delta_nb_vs_best_default"] > 0.0).any()):
                            sens_persist_count += 1

            bss_val = bss_oof["brier_skill_score"]
            if bss_val is not None and np.isfinite(bss_val) and bss_val >= 0.05:
                practical_mag = "MODERATE_IMPROVEMENT_OVER_PREVALENCE"
            elif bss_val is not None and np.isfinite(bss_val) and bss_val > 0.0:
                practical_mag = "NUMERICALLY_SMALL_IMPROVEMENT_OVER_PREVALENCE"
            else:
                practical_mag = "NO_IMPROVEMENT_OVER_PREVALENCE"

            step = float(dca_cfg["threshold_step"])
            rec = {
                "candidate_id": cid,
                "state_key": state_key,
                "is_wp03_recommended_state": state_key == wp03_rec_state,
                "brier_model": bss_oof["brier_model"],
                "brier_oof_prevalence_ref": bss_oof["brier_reference"],
                "bss_vs_oof_prevalence": bss_val,
                "bss_oof_ci_95_lower": bss_oof["bss_ci_95_lower"],
                "bss_oof_ci_95_upper": bss_oof["bss_ci_95_upper"],
                "bss_vs_insample_prevalence_optimistic": bss_in,
                "practical_bss_magnitude": practical_mag,
                "n_thresholds_exceeding_treat_all_and_none": int(len(pos_def)),
                "n_thresholds_exceeding_all_and_prev_baseline": int(len(pos_all)),
                "n_thresholds_ci_lower_above_defaults": int(len(ci_pos)),
                "regions_exceeding_defaults": str(_format_threshold_ranges(pos_def, step)),
                "regions_ci_supported": str(_format_threshold_ranges(ci_pos, step)),
                "regions_no_clear_benefit": str(_format_threshold_ranges(no_ben, step)),
                "peak_delta_nb_vs_defaults": float(peak_row["delta_nb_vs_best_default"]),
                "peak_delta_nb_threshold": float(peak_row["threshold"]),
                "sensitivity_cohorts_with_positive_nb": f"{sens_persist_count}/{sens_total_checked}",
                "thresholds_clinically_validated": False,
            }
            rows.append(rec)
            candidate_summaries[cid][state_key] = rec

    t23_df = add_table_metadata(
        pd.DataFrame(rows),
        data_source=data_src,
        evaluation_scope="development_only_cohort_A_and_sensitivity_persistence",
        applicable_cohort="cohort_A_development",
        candidate_configuration=[f"{r['candidate_id']}:{r['state_key']}" for r in rows],
        exploratory_status="exploratory_threshold_grid_0_02_to_0_30_not_clinically_validated",
        result_availability="AVAILABLE",
        statistical_limitations=(
            "Threshold grid [0.02, 0.30] is exploratory without clinically validated intervention thresholds. "
            "Positive net benefit on development OOF data does not justify clinical deployment."
        ),
    )
    write_csv_atomic(t23_df, output_dir / "tables" / "T23_clinical_utility_and_baseline_comparison.csv")

    util_dir = output_dir / "clinical_utility"
    report_doc = {
        "experiment": "E19_clinical_utility_and_baseline_comparison",
        "data_mode": mode,
        "oof_prevalence_brier_reference": float(brier_score_loss(y, p_oof_prev)),
        "insample_prevalence_brier_reference": float(brier_score_loss(y, p_insample_prev)),
        "threshold_grid_exploratory": [float(dca_cfg["threshold_min"]), float(dca_cfg["threshold_max"])],
        "thresholds_clinically_validated": False,
        "clinical_intervention_justified_by_dca_alone": False,
        "candidate_summaries": candidate_summaries,
    }
    write_json(util_dir / "e19_clinical_utility_report.json", report_doc)

    md_lines = [
        "# Experiment E19 — Clinical Utility & Baseline Comparison Report",
        "",
        f"- **Data Mode**: `{mode}` (`{data_src}`)",
        f"- **Out-of-Fold Training-Fold Prevalence Brier Reference**: `{report_doc['oof_prevalence_brier_reference']:.6f}`",
        "- **Threshold Range**: `[0.02, 0.30]` (exploratory only; NOT clinically validated)",
        "",
        "## Nested Sigmoid Candidate Summary",
        "",
    ]
    def _fmt(v: Any) -> str:
        return f"{float(v):.4f}" if v is not None and np.isfinite(v) else "NA"

    for cid in ordered_ids:
        s = candidate_summaries[cid]["nested_sigmoid"]
        md_lines.append(
            f"- **{cid} (`nested_sigmoid`)**: BSS_oof=`{_fmt(s['bss_vs_oof_prevalence'])}` "
            f"(95% CI: `[{_fmt(s['bss_oof_ci_95_lower'])}, {_fmt(s['bss_oof_ci_95_upper'])}]`, `{s['practical_bss_magnitude']}`) | "
            f"Thresholds > Treat-All/None: `{s['n_thresholds_exceeding_treat_all_and_none']}/29` "
            f"(CI>0: `{s['n_thresholds_ci_lower_above_defaults']}`) | Peak dNB=`{s['peak_delta_nb_vs_defaults']:.5f}` at `pt={s['peak_delta_nb_threshold']:.2f}`"
        )
    # Save DCA grid snapshot with OOF prevalence curve for deterministic figure regeneration
    snap_frames = [
        e11_grid[e11_grid["state_key"].isin(["nested_sigmoid", "uncalibrated"])].copy()
    ]
    prev_snap = prev_curve.copy()
    prev_snap.insert(0, "candidate_id", "OOF_PREV")
    prev_snap.insert(1, "wp02_experiment_id", "E01_FS_B_prevalence_baseline")
    prev_snap.insert(2, "state_key", "oof_prevalence_baseline")
    snap_frames.append(prev_snap)
    write_csv_atomic(
        pd.concat(snap_frames, ignore_index=True),
        util_dir / "e19_dca_curves_snapshot.csv",
    )
    md_lines.append("")
    (util_dir / "clinical_utility_report.md").write_text("\n".join(md_lines), encoding="utf-8")

    return {"report": report_doc, "t23_df": t23_df}
