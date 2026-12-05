"""Experiment E13: Transparent model selection, required tables T08-T15, and WP04 handoff."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wp03.io_utils import data_source_label, write_csv_atomic, write_json


def _recommend_calibration_for_candidate(
    cal_rows: list[dict[str, Any]], rules: dict[str, Any]
) -> dict[str, Any]:
    by_state = {r["state_key"]: r for r in cal_rows}
    raw = by_state["uncalibrated"]
    sig = by_state["nested_sigmoid"]
    iso = by_state["nested_isotonic"]

    min_brier_gain = float(rules["prefer_simple_over_isotonic_min_brier_gain"])
    min_ll_gain = float(rules["prefer_simple_over_isotonic_min_logloss_gain"])
    max_boundary = float(rules["max_isotonic_boundary_fraction"])
    min_slope = float(rules["sigmoid_min_slope"])

    sig_slope_ok = (
        sig["calibration_slope"] is not None
        and np.isfinite(sig["calibration_slope"])
        and float(sig["calibration_slope"]) >= min_slope
    )
    sig_improves = (
        (sig["brier"] < raw["brier"] and sig["log_loss"] <= raw["log_loss"] + 0.005)
        or (sig["log_loss"] < raw["log_loss"] and sig["brier"] <= raw["brier"] + 0.002)
    )
    if sig_slope_ok and sig_improves:
        simple_choice = "nested_sigmoid"
        simple_row = sig
    else:
        simple_choice = "uncalibrated"
        simple_row = raw

    iso_gains = (
        (simple_row["brier"] - iso["brier"] >= min_brier_gain)
        and (simple_row["log_loss"] - iso["log_loss"] >= min_ll_gain)
    )
    iso_boundary_ok = float(iso["fraction_boundary_0_or_1"]) <= max_boundary
    if iso_gains and iso_boundary_ok:
        chosen_state = "nested_isotonic"
        rationale = (
            f"Nested isotonic calibration exceeded {simple_choice} by >= {min_brier_gain:.3f} Brier and "
            f">= {min_ll_gain:.3f} Log Loss with boundary fraction {iso['fraction_boundary_0_or_1']:.3f} <= {max_boundary:.2f}."
        )
    elif simple_choice == "nested_sigmoid":
        chosen_state = "nested_sigmoid"
        rationale = (
            "Nested sigmoid (Platt) calibration selected under sparse-event parsimony rule: improves proper "
            "scoring rules over uncalibrated probabilities without isotonic overfitting or boundary clustering."
        )
    else:
        chosen_state = "uncalibrated"
        rationale = (
            "Retained uncalibrated probabilities: neither nested sigmoid nor nested isotonic met prespecified "
            "improvement criteria over raw development predictions."
        )

    return {
        "recommended_state": chosen_state,
        "recommended_method": by_state[chosen_state]["calibration_method"],
        "rationale": rationale,
        "brier_selected": by_state[chosen_state]["brier"],
        "log_loss_selected": by_state[chosen_state]["log_loss"],
        "calibration_slope_selected": by_state[chosen_state]["calibration_slope"],
        "calibration_intercept_selected": by_state[chosen_state]["calibration_intercept"],
    }


def _metadata_columns(
    df: pd.DataFrame,
    *,
    data_source: str,
    evaluation_cohort: str,
    evidence_level: str,
    calibration_status: str | list[str],
) -> pd.DataFrame:
    out = df.copy()
    out["data_source_status"] = data_source
    out["evaluation_cohort"] = evaluation_cohort
    out["evidence_level"] = evidence_level
    out["calibration_status"] = calibration_status
    return out


def run_e13_selection_and_tables(
    wp01_bundle: dict[str, Any],
    wp02_bundle: dict[str, Any],
    candidate_registry: dict[str, Any],
    e07_report: dict[str, Any],
    e08_result: dict[str, Any],
    e09_result: dict[str, Any],
    e10_doc: dict[str, Any],
    e11_result: dict[str, Any],
    e12_result: dict[str, Any],
    config: dict[str, Any],
    output_dir: Path,
    mode: str,
) -> dict[str, Any]:
    """Generate required scientific tables T08-T15, auditable selection decisions, and WP04 handoff."""
    data_src = data_source_label(mode)
    eval_cohort = "development_only_holdout_sealed"
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    ordered_ids = [c["candidate_id"] for c in config["preserved_candidates"]]

    # T08: Shortlisted Candidate Registry
    t08_rows: list[dict[str, Any]] = []
    for entry in candidate_registry["candidates"]:
        obs = entry["original_exploratory_metrics"]["observed_in_input_wp02_or_reconstructed"]
        ref = entry["original_exploratory_metrics"]["user_reference_actual_wp02_metrics"]
        t08_rows.append(
            {
                "candidate_id": entry["candidate_id"],
                "wp02_experiment_id": entry["wp02_experiment_id"],
                "model_family": entry["model_family"],
                "feature_set": entry["feature_set"],
                "predictor_configuration": entry["predictor_configuration"],
                "feature_selection_procedure": entry["feature_selection_procedure"],
                "hyperparameter_configuration": entry["hyperparameter_configuration"],
                "preprocessing_mode": entry["preprocessing_pipeline_identity"]["mode"],
                "scaling_strategy": entry["preprocessing_pipeline_identity"]["scaling_strategy"],
                "missing_strategy": entry["preprocessing_pipeline_identity"]["missing_strategy"],
                "selection_bias_tier": entry["selection_bias_tier"],
                "artifact_source": entry["artifact_locations"]["artifact_source"],
                "reconstructed": entry["artifact_locations"]["reconstructed"],
                "wp02_observed_ap": obs.get("average_precision"),
                "wp02_observed_auroc": obs.get("auroc"),
                "wp02_observed_brier": obs.get("brier"),
                "user_ref_actual_wp02_ap": ref["average_precision"],
                "user_ref_actual_wp02_auroc": ref["auroc"],
                "user_ref_actual_wp02_brier": ref["brier"],
                "oof_csv_sha256": entry["model_and_config_hashes"]["oof_csv_sha256"],
                "candidate_spec_sha256": entry["model_and_config_hashes"]["candidate_spec_sha256"],
                "shortlisting_rationale": entry["shortlisting_rationale"],
                "statistical_limitations": entry["statistical_limitations"],
                "calibration_compatibility": entry["calibration_compatibility"],
            }
        )
    t08_df = _metadata_columns(
        pd.DataFrame(t08_rows),
        data_source=data_src,
        evaluation_cohort=eval_cohort,
        evidence_level="exploratory_shortlist_registry",
        calibration_status="uncalibrated_wp02_baseline",
    )
    write_csv_atomic(t08_df, tables_dir / "T08_shortlisted_candidate_registry.csv")

    # T09: Development Discrimination with Confidence Intervals
    e08_sum = e08_result["summary"]
    thr_df = e08_result["threshold_df"]
    t09_rows: list[dict[str, Any]] = []
    for cid in ordered_ids:
        csum = e08_sum["candidates"][cid]
        pt = csum["point_metrics"]
        cis = csum["bootstrap_cis"]
        exp_id = next(e["wp02_experiment_id"] for e in candidate_registry["candidates"] if e["candidate_id"] == cid)
        youden_row = thr_df[(thr_df["candidate_id"] == cid) & (thr_df["rule"] == "youden")].iloc[0]
        prev_row = thr_df[(thr_df["candidate_id"] == cid) & (thr_df["rule"] == "prevalence")].iloc[0]
        t09_rows.append(
            {
                "candidate_id": cid,
                "wp02_experiment_id": exp_id,
                "n": pt["n"],
                "events": pt["events"],
                "baseline_prevalence": pt["baseline_prevalence"],
                "average_precision": pt["average_precision"],
                "ap_ci_95_lower": cis["average_precision"]["ci_lower"],
                "ap_ci_95_upper": cis["average_precision"]["ci_upper"],
                "auroc": pt["auroc"],
                "auroc_ci_95_lower": cis["auroc"]["ci_lower"],
                "auroc_ci_95_upper": cis["auroc"]["ci_upper"],
                "brier": pt["brier"],
                "brier_ci_95_lower": cis["brier"]["ci_lower"],
                "brier_ci_95_upper": cis["brier"]["ci_upper"],
                "log_loss": pt["log_loss"],
                "log_loss_ci_95_lower": cis["log_loss"]["ci_lower"],
                "log_loss_ci_95_upper": cis["log_loss"]["ci_upper"],
                "sensitivity_at_0_50": pt["sensitivity"],
                "specificity_at_0_50": pt["specificity"],
                "precision_at_0_50": pt["precision"],
                "f1_at_0_50": pt["f1"],
                "balanced_accuracy_at_0_50": pt["balanced_accuracy"],
                "youden_oof_threshold_mean": float(youden_row["mean_fold_threshold"]),
                "sensitivity_youden_oof": float(youden_row["sensitivity"]),
                "specificity_youden_oof": float(youden_row["specificity"]),
                "precision_youden_oof": float(youden_row["precision"]),
                "f1_youden_oof": float(youden_row["f1"]),
                "balanced_accuracy_youden_oof": float(youden_row["balanced_accuracy"]),
                "prevalence_oof_threshold_mean": float(prev_row["mean_fold_threshold"]),
                "sensitivity_prevalence_oof": float(prev_row["sensitivity"]),
                "specificity_prevalence_oof": float(prev_row["specificity"]),
                "bootstrap_replicates_valid": e08_sum["n_valid_discrimination_replicates"],
                "bootstrap_replicates_invalid": e08_sum["n_invalid_discrimination_replicates"],
                "ci_type": e08_sum["ci_type"],
            }
        )
    t09_df = _metadata_columns(
        pd.DataFrame(t09_rows),
        data_source=data_src,
        evaluation_cohort=eval_cohort,
        evidence_level="exploratory_conditional_oof_uncertainty",
        calibration_status="uncalibrated",
    )
    write_csv_atomic(t09_df, tables_dir / "T09_development_discrimination_ci.csv")

    # T10: Calibration Metrics Before and After Cross-Fitting
    t10_raw_df = pd.DataFrame(e09_result["records"])
    cal_status_col = [
        "uncalibrated"
        if r["state_key"] == "uncalibrated"
        else ("cross_fitted_nested_primary" if r["is_fully_nested"] else "cross_fitted_conditional_oof_diagnostic")
        for r in e09_result["records"]
    ]
    t10_df = _metadata_columns(
        t10_raw_df,
        data_source=data_src,
        evaluation_cohort=eval_cohort,
        evidence_level="exploratory_calibration_evaluation",
        calibration_status=cal_status_col,
    )
    write_csv_atomic(t10_df, tables_dir / "T10_calibration_metrics_before_after.csv")

    # T11: Paired Model Comparisons
    t11_raw_df = pd.DataFrame(e10_doc["comparisons"])
    t11_df = _metadata_columns(
        t11_raw_df,
        data_source=data_src,
        evaluation_cohort=eval_cohort,
        evidence_level="exploratory_post_selection_bias",
        calibration_status=t11_raw_df["state_key"].tolist(),
    )
    write_csv_atomic(t11_df, tables_dir / "T11_paired_model_comparisons.csv")

    # T12: Decision Curve Net Benefit Summary (at anchor thresholds across uncalibrated & nested calibrated)
    grid_df = e11_result["grid_df"]
    anchors = [round(float(t), 4) for t in config["decision_curve"]["summary_anchor_thresholds"]]
    t12_raw_df = grid_df[grid_df["threshold"].round(4).isin(anchors)].copy()
    t12_df = _metadata_columns(
        t12_raw_df,
        data_source=data_src,
        evaluation_cohort=eval_cohort,
        evidence_level="exploratory_prespecified_threshold_grid",
        calibration_status=t12_raw_df["state_key"].tolist(),
    )
    write_csv_atomic(t12_df, tables_dir / "T12_decision_curve_net_benefit_summary.csv")

    # T13: Reduced-Feature Selection Stability (C03 L1 Top-30)
    t13_raw_df = e12_result["per_feature_df"].copy()
    t13_df = _metadata_columns(
        t13_raw_df,
        data_source=data_src,
        evaluation_cohort=eval_cohort,
        evidence_level="exploratory_training_fold_stability",
        calibration_status="not_applicable_feature_ranking",
    )
    write_csv_atomic(t13_df, tables_dir / "T13_reduced_feature_selection_stability.csv")

    # Auditable Model Selection & Calibration Recommendation (E13)
    parsimony_rules = config["calibration"]["parsimony_rules"]
    recs_by_cand: dict[str, dict[str, Any]] = {}
    for cid in ordered_ids:
        cand_cal_rows = [r for r in e09_result["records"] if r["candidate_id"] == cid]
        recs_by_cand[cid] = _recommend_calibration_for_candidate(cand_cal_rows, parsimony_rules)

    ap_sorted = sorted(ordered_ids, key=lambda c: (-e08_sum["candidates"][c]["point_metrics"]["average_precision"], c))
    top_ap_cand = ap_sorted[0]

    # Check paired AP & AUROC indistinguishability vs top_ap_cand
    comp_df = pd.DataFrame(e10_doc["comparisons"])
    indistinguishable_map: dict[str, bool] = {top_ap_cand: True}
    for cid in ordered_ids:
        if cid == top_ap_cand:
            continue
        sub = comp_df[
            (comp_df["state_key"] == "uncalibrated")
            & (comp_df["metric"].isin(["average_precision", "auroc"]))
            & (
                ((comp_df["candidate_a"] == top_ap_cand) & (comp_df["candidate_b"] == cid))
                | ((comp_df["candidate_a"] == cid) & (comp_df["candidate_b"] == top_ap_cand))
            )
        ]
        # Indistinguishable if no primary discrimination metric has paired 95% CI excluding 0.
        indistinguishable_map[cid] = not bool(sub["ci_excludes_zero"].any())

    dca_reg = pd.DataFrame(e11_result["summary"]["region_summaries"])
    l1_prim_agg = next(
        m for m in e12_result["report"]["method_summaries"] if m.get("regime") == "l1_primary_5fold"
    )

    t14_rows: list[dict[str, Any]] = []
    dispositions: dict[str, str] = {}
    for cid in ordered_ids:
        entry = next(e for e in candidate_registry["candidates"] if e["candidate_id"] == cid)
        pt = e08_sum["candidates"][cid]["point_metrics"]
        cis = e08_sum["candidates"][cid]["bootstrap_cis"]
        rec_cal = recs_by_cand[cid]
        dca_row = dca_reg[(dca_reg["candidate_id"] == cid) & (dca_reg["state_key"] == rec_cal["recommended_state"])].iloc[0]
        ap_rank = ap_sorted.index(cid) + 1

        if not e07_report["overall_passed"]:
            disp = "DO_NOT_ADVANCE_AUDIT_FAILURE"
        elif cid == top_ap_cand:
            disp = "ADVANCE_PRIMARY_EXPLORATORY_CANDIDATE"
        elif config["selection_rules"]["allow_multiple_candidates_when_indistinguishable"] and indistinguishable_map[cid]:
            disp = "ADVANCE_CO_CANDIDATE_INDISTINGUISHABLE"
        else:
            disp = "RETAIN_AS_BENCHMARK_COMPARATOR"
        dispositions[cid] = disp

        t14_rows.append(
            {
                "candidate_id": cid,
                "wp02_experiment_id": entry["wp02_experiment_id"],
                "model_family": entry["model_family"],
                "predictor_configuration": entry["predictor_configuration"],
                "selection_bias_tier": entry["selection_bias_tier"],
                "exploratory_ap_rank": ap_rank,
                "average_precision": pt["average_precision"],
                "ap_ci_95_lower": cis["average_precision"]["ci_lower"],
                "ap_ci_95_upper": cis["average_precision"]["ci_upper"],
                "auroc": pt["auroc"],
                "auroc_ci_95_lower": cis["auroc"]["ci_lower"],
                "auroc_ci_95_upper": cis["auroc"]["ci_upper"],
                "uncalibrated_brier": pt["brier"],
                "uncalibrated_log_loss": pt["log_loss"],
                "recommended_calibration_state": rec_cal["recommended_state"],
                "recommended_calibration_method": rec_cal["recommended_method"],
                "calibrated_brier_nested": rec_cal["brier_selected"],
                "calibrated_log_loss_nested": rec_cal["log_loss_selected"],
                "calibrated_slope_nested": rec_cal["calibration_slope_selected"],
                "calibrated_intercept_nested": rec_cal["calibration_intercept_selected"],
                "indistinguishable_from_top_ap_by_paired_ci": indistinguishable_map[cid],
                "dca_thresholds_above_default": int(dca_row["n_thresholds_above_best_default"]),
                "dca_peak_delta_nb": float(dca_row["peak_delta_nb_vs_best_default"]),
                "c03_l1_mean_jaccard_5fold": float(l1_prim_agg.get("mean_jaccard", np.nan)) if cid == "C03" else np.nan,
                "wp04_disposition": disp,
                "calibration_selection_rationale": rec_cal["rationale"],
                "statistical_limitations": entry["statistical_limitations"],
                "final_model_specification_status": "PENDING_HUMAN_FREEZE_AND_FULL_DEV_REFIT",
                "final_holdout_status": "SEALED_UNOPENED",
            }
        )

    t14_df = _metadata_columns(
        pd.DataFrame(t14_rows),
        data_source=data_src,
        evaluation_cohort=eval_cohort,
        evidence_level="exploratory_multi_criteria_assessment",
        calibration_status=[recs_by_cand[c]["recommended_state"] for c in ordered_ids],
    )
    write_csv_atomic(t14_df, tables_dir / "T14_final_development_candidate_assessment.csv")

    # T15: WP04 Scientific Handoff
    t15_rows: list[dict[str, Any]] = []
    for cid in ordered_ids:
        entry = next(e for e in candidate_registry["candidates"] if e["candidate_id"] == cid)
        rec_cal = recs_by_cand[cid]
        if rec_cal["recommended_method"] == "uncalibrated":
            cal_fit_req = "No post-hoc recalibration applied unless frozen otherwise before holdout unsealing."
        else:
            cal_fit_req = (
                f"Generate development OOF predictions on all development folds, fit a single {rec_cal['recommended_method']} "
                "calibrator on development OOF predictions, and apply strictly to sealed holdout once authorized."
            )
        t15_rows.append(
            {
                "candidate_id": cid,
                "wp02_experiment_id": entry["wp02_experiment_id"],
                "wp04_disposition": dispositions[cid],
                "model_family": entry["model_family"],
                "feature_set": entry["feature_set"],
                "predictor_configuration": entry["predictor_configuration"],
                "preprocessing_class": entry["preprocessing_pipeline_identity"]["class"],
                "preprocessing_mode": entry["preprocessing_pipeline_identity"]["mode"],
                "preprocessing_spec_sha256": entry["preprocessing_pipeline_identity"]["preprocessing_specification_sha256"],
                "recommended_calibration_method": rec_cal["recommended_method"],
                "full_dev_refit_requirement": (
                    f"Refit {entry['model_family']} ({entry['hyperparameter_configuration']}) strictly on "
                    "cohort_A_development.csv with fold-frozen preprocessing specification before holdout scoring."
                ),
                "calibrator_refit_requirement": cal_fit_req,
                "holdout_evaluation_plan": "Single-shot untouched cohort_A_holdout.csv evaluation ONLY after human authorization.",
                "holdout_accessed": False,
                "holdout_scored": False,
            }
        )
    t15_df = _metadata_columns(
        pd.DataFrame(t15_rows),
        data_source=data_src,
        evaluation_cohort=eval_cohort,
        evidence_level="wp04_prespecified_handoff_protocol",
        calibration_status=[recs_by_cand[c]["recommended_state"] for c in ordered_ids],
    )
    write_csv_atomic(t15_df, tables_dir / "T15_wp04_scientific_handoff.csv")

    handoff_doc = {
        "schema_version": "wp03-wp04-handoff-v1",
        "protocol_version": config["protocol_version"],
        "data_mode": mode,
        "data_source_status": data_src,
        "holdout_accessed": False,
        "holdout_scored": False,
        "final_evaluation_authorized": False,
        "e07_audit_passed": bool(e07_report["overall_passed"]),
        "selection_protocol_stages": {
            "stage_1_exploratory_development_ranking": ap_sorted,
            "stage_2_wp04_candidate_dispositions": dispositions,
            "stage_3_final_model_specification": "PENDING_HUMAN_FREEZE_AND_FULL_DEV_REFIT",
            "stage_4_final_holdout_assessment": "SEALED_HOLDOUT_UNOPENED_REQUIRES_EXPLICIT_AUTHORIZATION",
        },
        "prespecified_selection_rules": config["selection_rules"],
        "parsimony_calibration_rules": parsimony_rules,
        "candidates": t15_rows,
        "frozen_wp01_hashes": wp01_bundle["frozen_hashes"],
        "wp02_run_hash": wp02_bundle["manifest"]["run_hash"],
        "mandatory_wp04_gates": [
            "Obtain explicit human approval of the final candidate subset and calibration specification before opening splits/holdout_sealed/cohort_A_holdout.csv.",
            "Fit final preprocessing + model + feature selector strictly on cohort_A_development.csv using frozen WP01 specification.",
            "Fit final calibrator strictly on development OOF predictions (never on holdout labels).",
            "Score cohort_A_holdout.csv once with bootstrap CIs, calibration metrics, and prespecified clinical thresholds.",
        ],
    }
    handoff_dir = output_dir / "wp04_handoff"
    write_json(handoff_dir / "wp04_handoff.json", handoff_doc)

    md_lines = [
        "# WP04 Scientific Handoff Plan",
        "",
        f"- **Data Mode**: `{mode}` (`{data_src}`)",
        "- **Holdout Status**: SEALED (`holdout_accessed = False`, `holdout_scored = False`)",
        f"- **E07 Audit Passed**: `{e07_report['overall_passed']}`",
        "",
        "## Preserved Candidates & WP04 Dispositions",
        "",
    ]
    for row in t14_rows:
        md_lines.append(
            f"- **{row['candidate_id']} (`{row['wp02_experiment_id']}`)**: "
            f"`{row['wp04_disposition']}` | AP={row['average_precision']:.4f} "
            f"({row['ap_ci_95_lower']:.4f}, {row['ap_ci_95_upper']:.4f}) | "
            f"AUROC={row['auroc']:.4f} | Recommended Calibration=`{row['recommended_calibration_method']}`"
        )
    md_lines.extend(
        [
            "",
            "## Mandatory Pre-Unsealing Gates",
            "1. Human researcher freezes final candidate selection and calibration procedure.",
            "2. Fit final preprocessing, feature selection (if applicable), and estimator strictly on `cohort_A_development.csv`.",
            "3. Fit final calibrator strictly on development OOF predictions.",
            "4. Authorize single-shot evaluation of `splits/holdout_sealed/cohort_A_holdout.csv`.",
            "",
        ]
    )
    (handoff_dir / "wp04_execution_plan.md").write_text("\n".join(md_lines), encoding="utf-8")

    return {"handoff": handoff_doc, "t14_df": t14_df, "t15_df": t15_df}
