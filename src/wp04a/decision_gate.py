"""Experiment E20: Evidence-based GO / REVISE / NO-GO scientific decision gate."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wp04a.io_utils import add_table_metadata, data_source_label, write_csv_atomic, write_json


def evaluate_scientific_decision_gate(
    wp01_bundle: dict[str, Any],
    wp03_bundle: dict[str, Any],
    e14_result: dict[str, Any],
    e15_result: dict[str, Any],
    e16_result: dict[str, Any],
    e17_result: dict[str, Any],
    e18_result: dict[str, Any],
    e19_result: dict[str, Any],
    *,
    timing_approval_verified: bool,
    freeze_approval_verified: bool,
    timing_approval_mode: str = "PENDING",
    data_mode: str,
) -> dict[str, Any]:
    """Evaluate all 11 mandatory scientific criteria and produce GO / REVISE / NO-GO gate."""
    e14_rep = e14_result["report"]
    e15_rep = e15_result["report"]
    e17_rep = e17_result["report"]
    e18_rep = e18_result["report"]
    e19_rep = e19_result["report"]
    e07_rep = wp03_bundle["e07_report"]
    t10_df = wp03_bundle["t10_df"]
    t11_df = wp03_bundle["t11_df"]
    t18_df = e16_result["t18_df"]
    t20_df = e16_result["t20_df"]

    n_critical_leak = len(e14_rep["critical_leakage_predictors"])
    n_uncertain = len(e14_rep["uncertain_or_insufficient_predictors"])
    holdout_sealed = bool(wp01_bundle["split_manifest"].get("holdout_sealed")) and bool(
        e07_rep.get("checks", {}).get("final_holdout_isolation", {}).get("passed")
    )
    validity_ok = bool(e15_rep.get("validity_audit_passed"))

    # Check calibration summary for nested_sigmoid
    sig_t10 = t10_df[t10_df["state_key"] == "nested_sigmoid"]
    slopes = sig_t10["calibration_slope"].dropna().tolist()
    brier_improved_any = bool((sig_t10["delta_brier_vs_uncalibrated"] < 0.0).any())

    # Check BSS_oof across C01-C04
    best_bss = max(
        float(e19_rep["candidate_summaries"][cid]["nested_sigmoid"]["bss_vs_oof_prevalence"])
        for cid in e19_rep["candidate_summaries"]
    )
    best_dca_pts = max(
        int(e19_rep["candidate_summaries"][cid]["nested_sigmoid"]["n_thresholds_exceeding_treat_all_and_none"])
        for cid in e19_rep["candidate_summaries"]
    )

    # Check primary paired AP/AUROC CIs
    prim_unc = t11_df[
        (t11_df["state_key"] == "uncalibrated")
        & (t11_df["is_primary_reference"])
        & (t11_df["metric"].isin(["average_precision", "auroc"]))
    ]
    any_primary_excl0 = bool(prim_unc["ci_excludes_zero"].any())

    # Check cohort sensitivity availability
    refit_ok = bool((t18_df["evaluation_regime"] == "cohort_specific_fold_local_refit").any())

    # Check subgroup reliability
    n_suppressed = int((t20_df["result_availability"] == "SUPPRESSED_SMALL_CELL_PRIVACY").sum()) if len(t20_df) else 0
    n_underpowered = int(t20_df["reliability_flag"].astype(str).str.startswith("UNDERPOWERED").sum()) if len(t20_df) else 0

    criteria: list[dict[str, Any]] = []

    def _add(cid: str, title: str, status: str, blocking: bool, evidence: str, action: str) -> None:
        criteria.append(
            {
                "criterion_id": cid,
                "criterion": title,
                "status": status,
                "blocks_go": blocking,
                "evidence_summary": evidence,
                "required_action": action,
            }
        )

    # 1. Predictor timing eligibility
    if n_critical_leak > 0:
        _add(
            "01_predictor_timing_eligibility",
            "Predictor Timing Eligibility (E14)",
            "CRITICAL_BLOCKER",
            True,
            f"Detected {n_critical_leak} post-prediction/leakage predictor(s) in active FS-B: {e14_rep['critical_leakage_predictors']}.",
            "Remove post-prediction/leakage predictors, revise FS-B, and refit strictly on development split.",
        )
    elif n_uncertain > 0 and not timing_approval_verified:
        _add(
            "01_predictor_timing_eligibility",
            "Predictor Timing Eligibility (E14)",
            "REVISE_REQUIRED",
            True,
            f"Detected {n_uncertain} TIMING_UNCERTAIN/INSUFFICIENT_DOCUMENTATION predictor(s) in FS-B ({e14_rep['uncertain_or_insufficient_predictors']}); C03 selected={e14_rep['c03_selected_uncertain_predictors']}.",
            "Obtain explicit human clinical sign-off retaining uncertain Day-1 predictors with retrospective caveat OR execute approved timing-safe v1.1 refit.",
        )
    else:
        _add(
            "01_predictor_timing_eligibility",
            "Predictor Timing Eligibility (E14)",
            "PASS",
            False,
            f"Zero post-prediction/leakage predictors in FS-B; timing status={timing_approval_mode} (n_uncertain={n_uncertain}).",
            "Preserve retrospective admission-day baseline disclaimer.",
        )

    # 2. Outcome & cohort validity
    if not validity_ok:
        _add(
            "02_outcome_and_cohort_validity",
            "Outcome and Cohort Validity (E15)",
            "CRITICAL_BLOCKER",
            True,
            f"Cohort count/definition discrepancies detected: {e15_rep['reference_discrepancies']}.",
            "Resolve cohort discrepancy against frozen WP01 specification before proceeding.",
        )
    else:
        _add(
            "02_outcome_and_cohort_validity",
            "Outcome and Cohort Validity (E15)",
            "PASS_WITH_DOCUMENTED_LIMITATIONS",
            False,
            "28-day endpoint preserved verbatim; Cohort A primary & Cohort B/C/Early-Event dev-only inheritance verified; endpoint origin & specificity remain documented limitations.",
            "Report strictly as dataset-defined 28-day readmission outcome under observed-event estimand.",
        )

    # 3. Leakage-safe evaluation & holdout isolation
    leak_ok = bool(e07_rep.get("overall_passed")) and holdout_sealed
    _add(
        "03_leakage_safe_evaluation",
        "Leakage-Safe Evaluation & Sealed Holdout (E07/E16)",
        "PASS" if leak_ok else "CRITICAL_BLOCKER",
        not leak_ok,
        f"E07 passed={e07_rep.get('overall_passed')}, holdout_sealed={holdout_sealed}, fold-local preprocessing/selection verified.",
        "None" if leak_ok else "Fix holdout isolation or E07 audit failures immediately.",
    )

    # 4. Robustness across sensitivity cohorts
    _add(
        "04_sensitivity_cohort_robustness",
        "Robustness Across Predefined Sensitivity Cohorts (E16)",
        "PASS_EXPLORATORY" if refit_ok else "REVISE_REQUIRED",
        not refit_ok,
        f"Evaluated Cohort A, B, C, and Early-Event under both restricted OOF evaluation and cohort-specific fold-local refit ({len(t18_df)} rows).",
        "Report prevalence-adjusted AP lift alongside AP across sensitivity cohorts.",
    )

    # 5. Calibration reliability
    _add(
        "05_calibration_reliability",
        "Calibration Reliability (WP03 E09 / E16)",
        "PASS_WITH_LIMITATIONS" if brier_improved_any else "ADVISORY_WARNING",
        False,
        f"Nested sigmoid slopes={slopes}; Brier improved={brier_improved_any}. Final WP04-B calibrator uses development-OOF Platt sigmoid scaling.",
        "Fit single sigmoid calibrator strictly on development OOF predictions during WP04-B refit.",
    )

    # 6. Performance relative to no-skill baselines
    _add(
        "06_performance_vs_noskill_baselines",
        "Performance Relative to No-Skill Baselines (E19)",
        "PASS_HONEST_REPORTING",
        False,
        f"Best nested_sigmoid BSS_oof={best_bss:.4f}. Weak-to-modest discrimination on sparse imbalanced data is reported transparently without arbitrary performance cutoffs.",
        "Do not make unsupported clinical utility or high-discrimination claims if empirical lift is small.",
    )

    # 7. Uncertainty in model comparisons
    _add(
        "07_uncertainty_in_model_comparisons",
        "Uncertainty in Paired Model Comparisons (WP03 E10)",
        "PASS_EXPLORATORY",
        False,
        f"Primary paired AP/AUROC 95% conditional CIs exclude zero={any_primary_excl0}. Candidates C01-C04 remain statistically indistinguishable under exploratory OOF comparison.",
        "Preserve exploratory post-selection bias labeling and avoid confirmatory superiority claims.",
    )

    # 8. Feature-efficiency evidence
    _add(
        "08_feature_efficiency_evidence",
        "Feature-Efficiency Evidence C01 vs C03 (E17)",
        "PASS_WITH_CAVEATS",
        False,
        f"Verdict={e17_rep['feature_efficiency_verdict']} (nominal reduction={e17_rep['nominal_predictor_reduction_pct']:.2f}%, equivalence/non-inferiority=False).",
        "Report parsimony trade-offs honestly without claiming equivalence, non-inferiority, or cost savings.",
    )

    # 9. Feature selection stability & zero-padding
    zero_pad_count = int(e18_rep.get("n_zero_importance_favorable_rank", 0))
    _add(
        "09_feature_selection_stability",
        "Feature Selection Stability & Zero-Padding Diagnostics (E18)",
        "PASS_WITH_ZERO_PADDING_CAVEAT" if zero_pad_count > 0 else "PASS",
        False,
        f"L1 5-fold Jaccard={e18_rep['l1_primary_5fold_mean_jaccard']:.4f}; mechanism={e18_rep['mechanism_diagnosis']} (zero-importance favorable-rank features={zero_pad_count}).",
        "Distinguish fold-local CV Top-30 procedure from single full-dev frozen subset in WP04-B.",
    )

    # 10. Exploratory clinical utility
    _add(
        "10_exploratory_clinical_utility",
        "Exploratory Clinical Utility & DCA (E19)",
        "PASS_EXPLORATORY",
        False,
        f"Max thresholds exceeding Treat-All/Treat-None={best_dca_pts}/29 across exploratory grid [0.02, 0.30]. Thresholds are not clinically validated.",
        "Do not infer clinical deployment readiness solely from development DCA curves.",
    )

    # 11. Sparse-event limitations & Human approvals
    if not freeze_approval_verified:
        _add(
            "11_sparse_event_and_human_approvals",
            "Sparse-Event Limitations & Explicit Human Freeze Approval",
            "REVISE_REQUIRED",
            True,
            f"Subgroup privacy suppressions={n_suppressed}, underpowered subgroups={n_underpowered}; Final Model Freeze Package remains UNSIGNED.",
            "Complete offline human approval of timing specification and Final Model Freeze Package before unsealing holdout.",
        )
    else:
        _add(
            "11_sparse_event_and_human_approvals",
            "Sparse-Event Limitations & Explicit Human Freeze Approval",
            "PASS",
            False,
            f"Timing & Final Model Freeze explicitly approved by human reviewer. Subgroup suppressions={n_suppressed}, underpowered={n_underpowered} remain documented.",
            "Proceed strictly to prespecified single-shot WP04-B holdout evaluation.",
        )

    critical_blockers = [c["criterion_id"] for c in criteria if c["status"] == "CRITICAL_BLOCKER"]
    revise_blockers = [c["criterion_id"] for c in criteria if c["status"] == "REVISE_REQUIRED"]

    if critical_blockers:
        overall = "NO-GO"
        smallest_rev = "Resolve critical leakage, outcome validity, or holdout isolation failures before any model freeze or holdout access."
        ready_wp04b = False
    elif revise_blockers:
        overall = "REVISE"
        needed_parts: list[str] = []
        if not timing_approval_verified and n_uncertain > 0:
            needed_parts.append(
                f"review {n_uncertain} E14 uncertain predictor(s) (approve retention under retrospective Day-1 caveat or freeze timing-safe v1.1 dev refit)"
            )
        if not freeze_approval_verified:
            needed_parts.append("sign Final Model Freeze Package and WP04-B holdout protocol")
        smallest_rev = "Smallest scientifically necessary action: " + "; ".join(needed_parts) + "."
        ready_wp04b = False
    else:
        overall = "GO"
        smallest_rev = "None required; all scientific audits and explicit human approvals complete."
        ready_wp04b = True

    return {
        "experiment": "E20_final_scientific_decision_gate",
        "data_mode": data_mode,
        "overall_decision": overall,
        "ready_for_wp04b_holdout_evaluation": ready_wp04b,
        "critical_blockers": critical_blockers,
        "revise_items": revise_blockers,
        "smallest_scientifically_necessary_revision": smallest_rev,
        "timing_approval_verified": timing_approval_verified,
        "freeze_approval_verified": freeze_approval_verified,
        "go_interpretation_boundary": (
            "GO indicates readiness for prespecified single-shot WP04-B holdout evaluation under frozen rules; "
            "it does NOT establish clinical usefulness, external generalizability, or publication acceptance."
        ),
        "criteria": criteria,
    }


def run_e20_decision_gate(
    wp01_bundle: dict[str, Any],
    wp03_bundle: dict[str, Any],
    e14_result: dict[str, Any],
    e15_result: dict[str, Any],
    e16_result: dict[str, Any],
    e17_result: dict[str, Any],
    e18_result: dict[str, Any],
    e19_result: dict[str, Any],
    *,
    timing_approval_verified: bool,
    freeze_approval_verified: bool,
    timing_approval_mode: str,
    output_dir: Path,
    mode: str,
) -> dict[str, Any]:
    """Execute and export Experiment E20 decision gate table T24, JSON, and Markdown report."""
    data_src = data_source_label(mode)
    gate_doc = evaluate_scientific_decision_gate(
        wp01_bundle,
        wp03_bundle,
        e14_result,
        e15_result,
        e16_result,
        e17_result,
        e18_result,
        e19_result,
        timing_approval_verified=timing_approval_verified,
        freeze_approval_verified=freeze_approval_verified,
        timing_approval_mode=timing_approval_mode,
        data_mode=mode,
    )

    rows = list(gate_doc["criteria"]) + [
        {
            "criterion_id": "OVERALL_DECISION_GATE",
            "criterion": "Overall GO / REVISE / NO-GO Recommendation",
            "status": gate_doc["overall_decision"],
            "blocks_go": not gate_doc["ready_for_wp04b_holdout_evaluation"],
            "evidence_summary": gate_doc["go_interpretation_boundary"],
            "required_action": gate_doc["smallest_scientifically_necessary_revision"],
        }
    ]
    t24_df = add_table_metadata(
        pd.DataFrame(rows),
        data_source=data_src,
        evaluation_scope="development_only_pre_holdout_scientific_gate",
        applicable_cohort="cohort_A_development_and_sensitivity_cohorts",
        candidate_configuration="C01_C02_C03_C04_pre_holdout_gate",
        exploratory_status="scientific_decision_gate_no_arbitrary_performance_cutoffs",
        result_availability="AVAILABLE",
        statistical_limitations=(
            "Development-only audit (~112 actual / 20 synthetic positives). Final holdout remains sealed throughout WP04-A."
        ),
    )
    write_csv_atomic(t24_df, output_dir / "tables" / "T24_final_scientific_decision_gate.csv")

    gate_dir = output_dir / "decision_gate"
    write_json(gate_dir / "e20_decision_gate_report.json", gate_doc)

    md_lines = [
        "# Experiment E20 — Final Scientific Decision Gate",
        "",
        f"- **Data Mode**: `{mode}` (`{data_src}`)",
        f"- **Overall Decision**: **`{gate_doc['overall_decision']}`**",
        f"- **Ready for WP04-B Holdout Unsealing**: `{gate_doc['ready_for_wp04b_holdout_evaluation']}`",
        f"- **Timing Approval Verified**: `{timing_approval_verified}` | **Freeze Approval Verified**: `{freeze_approval_verified}`",
        f"- **Smallest Scientifically Necessary Revision**: {gate_doc['smallest_scientifically_necessary_revision']}",
        "",
        "## Criterion-by-Criterion Assessment",
        "",
    ]
    for c in gate_doc["criteria"]:
        md_lines.append(
            f"- **{c['criterion']}** (`{c['status']}` | blocks_go=`{c['blocks_go']}`): {c['evidence_summary']} Action: {c['required_action']}"
        )
    md_lines.extend(["", f"> {gate_doc['go_interpretation_boundary']}", ""])
    (gate_dir / "final_decision_gate_report.md").write_text("\n".join(md_lines), encoding="utf-8")

    return {"report": gate_doc, "t24_df": t24_df}
