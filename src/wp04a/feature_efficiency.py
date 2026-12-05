"""Experiment E17: Feature efficiency & contribution validation (C01 full FS-B vs C03 L1 Top-30)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from wp03.bootstrap import safe_log_loss
from wp03.calibration import compute_calibration_intercept_and_slope
from wp03.comparison import _paired_diff_summary
from wp03.decision_curve import compute_net_benefit_curve
from wp04a.io_utils import add_table_metadata, data_source_label, safe_child, write_csv_atomic, write_json
from wp04a.robustness import compute_oof_prevalence_baseline


def _inspect_model_complexity(
    wp02_bundle: dict[str, Any],
    wp03_bundle: dict[str, Any],
    cand_id: str,
) -> dict[str, Any]:
    entry = next(c for c in wp03_bundle["candidate_registry"]["candidates"] if c["candidate_id"] == cand_id)
    details = wp03_bundle["details_by_cand"][cand_id]
    wp02_dir: Path = wp02_bundle["wp02_dir"]
    wp03_dir: Path = wp03_bundle["wp03_dir"]
    n_selected_orig = [len(d.get("selected", [])) for d in details]
    encoded_widths: list[int] = []

    for fp in entry["artifact_locations"]["fold_model_paths"]:
        p = Path(fp)
        if not p.is_file():
            marker = "reconstructed_candidates" if entry["artifact_locations"].get("reconstructed") else "checkpoints"
            base = wp03_dir if marker == "reconstructed_candidates" else wp02_dir
            parts = p.parts
            if marker in parts:
                idx = len(parts) - 1 - parts[::-1].index(marker)
                p = safe_child(base, Path(*parts[idx:]))
        if p.is_file():
            pipe = joblib.load(p)
            pre = pipe.named_steps["preprocessor"]
            encoded_widths.append(int(len(pre.get_feature_names_out())))

    return {
        "mean_selected_original_predictors": float(np.mean(n_selected_orig)) if n_selected_orig else np.nan,
        "mean_encoded_design_columns": float(np.mean(encoded_widths)) if encoded_widths else np.nan,
    }


def run_e17_feature_efficiency(
    wp01_bundle: dict[str, Any],
    wp02_bundle: dict[str, Any],
    wp03_bundle: dict[str, Any],
    e14_result: dict[str, Any],
    e16_result: dict[str, Any],
    e18_result: dict[str, Any],
    config: dict[str, Any],
    output_dir: Path,
    mode: str,
) -> dict[str, Any]:
    """Run Experiment E17 comparing C01 (Full FS-B LR) vs C03 (L1 Top-30 LR) across matched metrics."""
    data_src = data_source_label(mode)
    conf_level = float(config["bootstrap"]["confidence_level"])
    eps_ll = float(config["calibration"]["log_loss_eps"])
    boot_indices = wp03_bundle["boot_indices"]
    boot_arrays = wp03_bundle["boot_arrays"]
    oof_preds = wp03_bundle["oof_predictions"]

    n_fs_b = len(wp01_bundle["gate"]["approved_fs_b"])
    n_fs_a = len(wp01_bundle["gate"]["approved_fs_a"])
    k_c03 = min(30, n_fs_b)
    nominal_reduction_pct = round(((n_fs_b - k_c03) / max(1, n_fs_b)) * 100.0, 2)

    c01_comp = _inspect_model_complexity(wp02_bundle, wp03_bundle, "C01")
    c03_comp = _inspect_model_complexity(wp02_bundle, wp03_bundle, "C03")

    t10 = wp03_bundle["t10_df"]
    t11 = wp03_bundle["t11_df"]
    t14 = wp03_bundle["t14_df"]
    e11_grid = wp03_bundle["e11_grid_df"]

    y = oof_preds["C01"]["uncalibrated"]["y"].to_numpy(dtype=int)
    folds = oof_preds["C01"]["uncalibrated"]["fold"].to_numpy(dtype=int)
    p_oof_prev = compute_oof_prevalence_baseline(y, folds)
    brier_oof_prev = float(brier_score_loss(y, p_oof_prev))

    # Build bootstrap arrays for nested_sigmoid & BSS_oof so C03 vs C01 paired CIs work across both states
    n_rep = int(boot_indices.shape[0])
    sig_arrays: dict[str, dict[str, np.ndarray]] = {}
    for cid in ("C01", "C03"):
        p_sig = oof_preds[cid]["nested_sigmoid"]["p"].to_numpy(dtype=float)
        p_raw = oof_preds[cid]["uncalibrated"]["p"].to_numpy(dtype=float)
        sig_arrays[cid] = {
            "average_precision": np.empty(n_rep, dtype=float),
            "auroc": np.empty(n_rep, dtype=float),
            "brier": np.empty(n_rep, dtype=float),
            "log_loss": np.empty(n_rep, dtype=float),
            "bss_oof_sig": np.empty(n_rep, dtype=float),
            "bss_oof_raw": np.empty(n_rep, dtype=float),
        }
        for b in range(n_rep):
            idx = boot_indices[b]
            yb = y[idx]
            pb_sig = p_sig[idx]
            pb_raw = p_raw[idx]
            b_prev = float(np.mean((p_oof_prev[idx] - yb) ** 2))
            b_s = float(np.mean((pb_sig - yb) ** 2))
            b_r = float(np.mean((pb_raw - yb) ** 2))
            sig_arrays[cid]["brier"][b] = b_s
            p_clip = np.clip(pb_sig, eps_ll, 1.0 - eps_ll)
            sig_arrays[cid]["log_loss"][b] = float(-np.mean(yb * np.log(p_clip) + (1 - yb) * np.log(1.0 - p_clip)))
            sig_arrays[cid]["bss_oof_sig"][b] = 1.0 - b_s / b_prev if b_prev > 0 else np.nan
            sig_arrays[cid]["bss_oof_raw"][b] = 1.0 - b_r / b_prev if b_prev > 0 else np.nan
            if len(np.unique(yb)) == 2:
                sig_arrays[cid]["average_precision"][b] = float(average_precision_score(yb, pb_sig))
                sig_arrays[cid]["auroc"][b] = float(roc_auc_score(yb, pb_sig))
            else:
                sig_arrays[cid]["average_precision"][b] = np.nan
                sig_arrays[cid]["auroc"][b] = np.nan

    t19_df: pd.DataFrame = e16_result["t19_df"]
    t16_df: pd.DataFrame = e14_result["t16_df"]
    e18_rep = e18_result["report"]

    def _c01_c03_miss_delta(cid: str) -> float:
        sub = t19_df[
            (t19_df["analysis_type"] == "fold_local_imputation_sensitivity")
            & (t19_df["candidate_id"] == cid)
            & (t19_df["calibration_state"] == "uncalibrated")
        ]
        if len(sub) == 0:
            return np.nan
        base_ap = float(t14[t14["candidate_id"] == cid]["average_precision"].iloc[0])
        return float(sub["average_precision"].iloc[0]) - base_ap

    def _nb_at(cid: str, state: str, thr: float) -> float:
        sub = e11_grid[
            (e11_grid["candidate_id"] == cid)
            & (e11_grid["state_key"] == state)
            & (np.isclose(e11_grid["threshold"], thr, atol=1e-6))
        ]
        return float(sub["net_benefit_model"].iloc[0]) if len(sub) else np.nan

    # Timing exposure: uncertain FS-B predictors vs C03 Top-30 selected uncertain
    n_unc_fs_b = int(t16_df["temporal_eligibility"].isin(["TIMING_UNCERTAIN", "INSUFFICIENT_DOCUMENTATION"]).sum())
    n_unc_c03_sel = int(
        t16_df[
            t16_df["temporal_eligibility"].isin(["TIMING_UNCERTAIN", "INSUFFICIENT_DOCUMENTATION"])
            & (t16_df["c03_l1_selection_freq_5fold"].fillna(0.0) > 0.0)
        ].shape[0]
    )

    rows: list[dict[str, Any]] = []
    # Collect matched metrics across uncalibrated and nested_sigmoid
    c01_raw = oof_preds["C01"]["uncalibrated"]["p"].to_numpy(dtype=float)
    c03_raw = oof_preds["C03"]["uncalibrated"]["p"].to_numpy(dtype=float)
    c01_sig = oof_preds["C01"]["nested_sigmoid"]["p"].to_numpy(dtype=float)
    c03_sig = oof_preds["C03"]["nested_sigmoid"]["p"].to_numpy(dtype=float)

    def _add_metric_row(
        state: str,
        metric_name: str,
        val_c01: float,
        val_c03: float,
        arr_c01: np.ndarray | None,
        arr_c03: np.ndarray | None,
        m_key_for_dir: str,
        notes: str,
    ) -> None:
        if arr_c01 is not None and arr_c03 is not None:
            # C03 - C01 difference
            dinfo = _paired_diff_summary(val_c03, val_c01, arr_c03, arr_c01, conf_level, m_key_for_dir)
            diff_val = dinfo["point_diff"]
            ci_lo, ci_hi = dinfo["ci_lower"], dinfo["ci_upper"]
            excl0 = dinfo["ci_excludes_zero"]
        else:
            diff_val = float(val_c03 - val_c01) if np.isfinite(val_c01) and np.isfinite(val_c03) else np.nan
            ci_lo, ci_hi, excl0 = np.nan, np.nan, False
        rows.append(
            {
                "comparison_domain": "discrimination_calibration_or_utility",
                "state_key": state,
                "metric_or_attribute": metric_name,
                "c01_full_fs_b": val_c01,
                "c03_l1_top30": val_c03,
                "diff_c03_minus_c01": diff_val,
                "diff_ci_95_lower": ci_lo,
                "diff_ci_95_upper": ci_hi,
                "ci_excludes_zero": excl0,
                "interpretation_note": notes,
            }
        )

    for state, p1, p3, arr_src in (
        ("uncalibrated", c01_raw, c03_raw, boot_arrays),
        ("nested_sigmoid", c01_sig, c03_sig, sig_arrays),
    ):
        ap1, ap3 = float(average_precision_score(y, p1)), float(average_precision_score(y, p3))
        auc1, auc3 = float(roc_auc_score(y, p1)), float(roc_auc_score(y, p3))
        b1, b3 = float(brier_score_loss(y, p1)), float(brier_score_loss(y, p3))
        ll1, _ = safe_log_loss(y, p1, eps=eps_ll)
        ll3, _ = safe_log_loss(y, p3, eps=eps_ll)
        bss1 = float(1.0 - b1 / brier_oof_prev) if brier_oof_prev > 0 else np.nan
        bss3 = float(1.0 - b3 / brier_oof_prev) if brier_oof_prev > 0 else np.nan
        cal1 = compute_calibration_intercept_and_slope(y, p1, eps=eps_ll)
        cal3 = compute_calibration_intercept_and_slope(y, p3, eps=eps_ll)

        _add_metric_row(state, "average_precision", ap1, ap3, arr_src["C01"]["average_precision"], arr_src["C03"]["average_precision"], "average_precision", "Higher is better; CI including zero implies inconclusive superiority, NOT equivalence.")
        _add_metric_row(state, "auroc", auc1, auc3, arr_src["C01"]["auroc"], arr_src["C03"]["auroc"], "auroc", "Higher is better.")
        _add_metric_row(state, "brier", b1, b3, arr_src["C01"]["brier"], arr_src["C03"]["brier"], "brier", "Lower is better.")
        _add_metric_row(state, "log_loss", ll1, ll3, arr_src["C01"]["log_loss"], arr_src["C03"]["log_loss"], "log_loss", "Lower is better.")
        _add_metric_row(
            state,
            "brier_skill_score_oof",
            bss1,
            bss3,
            sig_arrays["C01"]["bss_oof_raw" if state == "uncalibrated" else "bss_oof_sig"],
            sig_arrays["C03"]["bss_oof_raw" if state == "uncalibrated" else "bss_oof_sig"],
            "average_precision",
            "Higher is better (>0 outperforms OOF prevalence baseline).",
        )
        _add_metric_row(state, "calibration_intercept", cal1["calibration_intercept"], cal3["calibration_intercept"], None, None, "brier", "Ideal = 0.0.")
        _add_metric_row(state, "calibration_slope", cal1["calibration_slope"], cal3["calibration_slope"], None, None, "average_precision", "Ideal = 1.0.")
        for thr in (0.05, 0.07, 0.10):
            _add_metric_row(state, f"dca_net_benefit_at_{thr:.2f}", _nb_at("C01", state, thr), _nb_at("C03", state, thr), None, None, "average_precision", "Exploratory Vickers-Elkin net benefit.")

    # Non-metric structural efficiency rows
    structural_rows = [
        ("complexity_and_governance", "N/A", "original_predictor_count", float(n_fs_b), float(k_c03), float(k_c03 - n_fs_b), np.nan, np.nan, False, f"Nominal original-predictor reduction = {nominal_reduction_pct:.2f}% ({n_fs_b} -> {k_c03}). Does NOT prove cost/time savings."),
        ("complexity_and_governance", "N/A", "mean_encoded_design_columns", c01_comp["mean_encoded_design_columns"], c03_comp["mean_encoded_design_columns"], c03_comp["mean_encoded_design_columns"] - c01_comp["mean_encoded_design_columns"], np.nan, np.nan, False, "Mean transformed design matrix width across 5 outer folds."),
        ("complexity_and_governance", "N/A", "mean_nonzero_l1_predictors_per_fold", float(n_fs_b), float(e18_rep["mean_nonzero_l1_per_fold"]), np.nan, np.nan, np.nan, False, "Actual nonzero L1 predictors at ranker C=0.1 before Top-30 zero-padding."),
        ("stability_and_timing", "N/A", "l1_5fold_mean_jaccard", 1.0, float(e18_rep["l1_primary_5fold_mean_jaccard"]), np.nan, np.nan, np.nan, False, "C01 uses all FS-B deterministically; C03 Top-30 Jaccard reflects fold-local selection + zero-padding."),
        ("stability_and_timing", "uncalibrated", "missingness_no_indicator_ap_delta", _c01_c03_miss_delta("C01"), _c01_c03_miss_delta("C03"), np.nan, np.nan, np.nan, False, "AP shift when removing missingness indicators."),
        ("stability_and_timing", "N/A", "timing_uncertain_predictors_exposed", float(n_unc_fs_b), float(n_unc_c03_sel), float(n_unc_c03_sel - n_unc_fs_b), np.nan, np.nan, False, "Count of TIMING_UNCERTAIN/INSUFFICIENT_DOCUMENTATION predictors exposed in model."),
    ]
    for r in structural_rows:
        rows.append(
            {
                "comparison_domain": r[0],
                "state_key": r[1],
                "metric_or_attribute": r[2],
                "c01_full_fs_b": r[3],
                "c03_l1_top30": r[4],
                "diff_c03_minus_c01": r[5],
                "diff_ci_95_lower": r[6],
                "diff_ci_95_upper": r[7],
                "ci_excludes_zero": r[8],
                "interpretation_note": r[9],
            }
        )

    t21_df = add_table_metadata(
        pd.DataFrame(rows),
        data_source=data_src,
        evaluation_scope="development_only_aligned_oof_C01_vs_C03",
        applicable_cohort="cohort_A_development",
        candidate_configuration="C01_full_FS_B_vs_C03_L1_top30",
        exploratory_status="exploratory_feature_efficiency_not_equivalence_or_noninferiority",
        result_availability="AVAILABLE",
        statistical_limitations=(
            "Conditional bootstrap CIs do not establish formal equivalence or non-inferiority (no margin was prespecified). "
            "Nominal predictor reduction does not establish lower monetary cost or clinical workload."
        ),
    )
    write_csv_atomic(t21_df, output_dir / "tables" / "T21_full_vs_reduced_feature_efficiency.csv")

    # Determine honest conclusion
    raw_ap_row = next(r for r in rows if r["state_key"] == "uncalibrated" and r["metric_or_attribute"] == "average_precision")
    sig_brier_row = next(r for r in rows if r["state_key"] == "nested_sigmoid" and r["metric_or_attribute"] == "brier")
    ap_diff = raw_ap_row["diff_c03_minus_c01"]
    ap_ci = [raw_ap_row["diff_ci_95_lower"], raw_ap_row["diff_ci_95_upper"]]
    zero_pad_issue = e18_rep["mean_zero_padded_slots_per_fold"] > 0

    if raw_ap_row["ci_excludes_zero"] and ap_diff < -0.02:
        verdict = "UNSUPPORTED_SUBSTANTIAL_DISCRIMINATION_LOSS"
    elif zero_pad_issue:
        verdict = "PROMISING_BUT_INCONCLUSIVE_WITH_ZERO_PADDING_AND_EQUIVALENCE_CAVEATS"
    else:
        verdict = "PROMISING_EXPLORATORY_PARSIMONY_INCONCLUSIVE_EQUIVALENCE"

    eff_dir = output_dir / "feature_efficiency"
    report_doc = {
        "experiment": "E17_feature_efficiency_validation",
        "data_mode": mode,
        "n_fs_a_predictors": n_fs_a,
        "n_fs_b_predictors": n_fs_b,
        "c03_target_k": k_c03,
        "nominal_predictor_reduction_pct": nominal_reduction_pct,
        "c01_complexity": c01_comp,
        "c03_complexity": c03_comp,
        "c03_minus_c01_uncalibrated_ap": {
            "point_diff": ap_diff,
            "ci_95": ap_ci,
            "ci_excludes_zero": raw_ap_row["ci_excludes_zero"],
        },
        "c03_minus_c01_nested_sigmoid_brier": {
            "point_diff": sig_brier_row["diff_c03_minus_c01"],
            "ci_95": [sig_brier_row["diff_ci_95_lower"], sig_brier_row["diff_ci_95_upper"]],
            "ci_excludes_zero": sig_brier_row["ci_excludes_zero"],
        },
        "scientific_distinctions": {
            "statistically_conclusive_superiority": bool(raw_ap_row["ci_excludes_zero"]),
            "formal_equivalence_established": False,
            "formal_non_inferiority_established": False,
            "prespecified_non_inferiority_margin": None,
            "monetary_or_workload_cost_savings_proven": False,
        },
        "feature_efficiency_verdict": verdict,
    }
    write_json(eff_dir / "e17_feature_efficiency_report.json", report_doc)

    md_lines = [
        "# Experiment E17 — Feature Efficiency & Contribution Validation Report",
        "",
        f"- **Data Mode**: `{mode}` (`{data_src}`)",
        f"- **Nominal Predictor Reduction (`C01 -> C03`)**: `{n_fs_b} -> {k_c03}` (**{nominal_reduction_pct:.2f}%** reduction)",
        f"- **Uncalibrated AP Difference (`C03 - C01`)**: `{ap_diff:+.6f}` (95% CI: `[{ap_ci[0]:.6f}, {ap_ci[1]:.6f}]`, excludes zero=`{raw_ap_row['ci_excludes_zero']}`)",
        f"- **Verdict**: `{verdict}`",
        "",
        "## Methodological Boundaries",
        "- Small observed differences and overlapping CIs reflect **lack of conclusive superiority**, NOT formal equivalence or non-inferiority (no margin was prespecified).",
        "- Predictor-count reduction does NOT automatically establish lower monetary cost, shorter acquisition time, or reduced clinical burden.",
        "- Fold-local Top-30 L1 selection includes zero-importance padded slots when fewer than 30 coefficients are nonzero (`mean_nonzero = "
        f"{e18_rep['mean_nonzero_l1_per_fold']:.2f}`).",
        "",
    ]
    (eff_dir / "feature_efficiency_conclusion.md").write_text("\n".join(md_lines), encoding="utf-8")

    return {"report": report_doc, "t21_df": t21_df}
