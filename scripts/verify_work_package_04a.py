"""Standalone WP04-A integrity verifier and aggregate-only scientific summary reporter."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wp04a.io_utils import read_json
from wp04a.verifier import verify_wp04a


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True, help="WP04-A output directory to verify")
    p.add_argument(
        "--summary",
        action="store_true",
        help="Print aggregate-only WP04-A scientific summary after verification passes",
    )
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = args.output_dir.resolve()
    result = verify_wp04a(out_dir)
    print(json.dumps(result))
    if result["passed"] and args.summary:
        e14 = read_json(out_dir / "timing_audit" / "e14_timing_audit_report.json")
        e15 = read_json(out_dir / "cohort_audit" / "e15_cohort_validity_report.json")
        e17 = read_json(out_dir / "feature_efficiency" / "e17_feature_efficiency_report.json")
        e18 = read_json(out_dir / "stability_diagnostics" / "e18_stability_diagnostics_report.json")
        e20 = read_json(out_dir / "decision_gate" / "e20_decision_gate_report.json")
        freeze_man = read_json(out_dir / "freeze_package" / "final_model_freeze_manifest.json")

        t17 = pd.read_csv(out_dir / "tables" / "T17_outcome_and_cohort_validity_summary.csv")
        t18 = pd.read_csv(out_dir / "tables" / "T18_cohort_sensitivity_analysis.csv")
        t20 = pd.read_csv(out_dir / "tables" / "T20_subgroup_performance_and_uncertainty.csv")
        t23 = pd.read_csv(out_dir / "tables" / "T23_clinical_utility_and_baseline_comparison.csv")
        t25 = pd.read_csv(out_dir / "tables" / "T25_proposed_final_model_freeze_specification.csv")

        print("\n=== 1. Scientific Audit Status (E14 Timing & E15 Outcome/Cohort) ===")
        print(f"Prediction setting: {e14['prediction_setting_adjudication']['adopted_setting_in_v1_0']}")
        print(f"FS-B timing counts: {e14['counts_by_timing_category']}")
        print(f"Critical timing/leakage issues: {e14['critical_leakage_predictors']}")
        print(f"Uncertain/insufficient timing predictors: {e14['uncertain_or_insufficient_predictors']}")
        print(f"Outcome validity passed: {e15['validity_audit_passed']} | Discrepancies: {e15['reference_discrepancies']}")
        print(
            t17[
                ["cohort_key", "cohort_role", "full_cohort_total_n", "full_cohort_events", "development_n", "development_events", "reference_count_status"]
            ].to_string(index=False)
        )

        print("\n=== 2. Robustness Summary (E16 Cohort Sensitivity & Subgroups) ===")
        t18_sub = t18[
            (t18["calibration_state"] == "nested_sigmoid")
            & (t18["evaluation_regime"] != "restricted_evaluation_existing_oof")
        ]
        print(
            t18_sub[
                ["cohort_key", "evaluation_regime", "candidate_id", "n", "events", "prevalence_baseline", "average_precision", "auroc", "brier_skill_score_oof"]
            ].to_string(index=False)
        )
        n_supp = int((t20["result_availability"] == "SUPPRESSED_SMALL_CELL_PRIVACY").sum())
        print(f"Subgroup cells suppressed for small-cell (<5) privacy: {n_supp}/{len(t20)}")

        print("\n=== 3. Feature-Efficiency & Stability Conclusions (E17 & E18) ===")
        print(
            f"Nominal predictor reduction (C01 -> C03): {e17['n_fs_b_predictors']} -> {e17['c03_target_k']} "
            f"({e17['nominal_predictor_reduction_pct']:.2f}%) | Verdict: {e17['feature_efficiency_verdict']}"
        )
        print(
            f"Uncalibrated AP diff (C03 - C01): {e17['c03_minus_c01_uncalibrated_ap']['point_diff']:.6f} "
            f"(95% CI: {e17['c03_minus_c01_uncalibrated_ap']['ci_95']})"
        )
        print(
            f"E18 L1 5-fold Jaccard={e18['l1_primary_5fold_mean_jaccard']:.4f} | "
            f"Mean nonzero L1/fold={e18['mean_nonzero_l1_per_fold']:.2f} | "
            f"Mechanism={e18['mechanism_diagnosis']}"
        )

        print("\n=== 4. Clinical Utility & Baseline Comparisons (E19, Nested Sigmoid) ===")
        t23_sig = t23[t23["state_key"] == "nested_sigmoid"]
        print(
            t23_sig[
                ["candidate_id", "brier_model", "brier_oof_prevalence_ref", "bss_vs_oof_prevalence", "practical_bss_magnitude", "n_thresholds_exceeding_treat_all_and_none", "peak_delta_nb_vs_defaults"]
            ].to_string(index=False)
        )

        print("\n=== 5. Decision Gate (E20), Approvals & WP04-B Readiness ===")
        print(f"Decision Gate: {e20['overall_decision']}")
        print(f"Smallest Necessary Revision: {e20['smallest_scientifically_necessary_revision']}")
        print(f"Freeze Status: {freeze_man['freeze_status']} | WP04-B Unsealing Authorized: {freeze_man['wp04b_holdout_unsealing_authorized']}")
        print(f"Holdout Accessed: {freeze_man['holdout_accessed']} | Holdout Scored: {freeze_man['holdout_scored']}")
        print(t25[["candidate_id", "proposed_wp04b_role", "role_approval_status"]].to_string(index=False))
        print(f"\nOffline clinical review HTML: {out_dir / 'approval_package' / 'wp04a_scientific_review.html'}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
