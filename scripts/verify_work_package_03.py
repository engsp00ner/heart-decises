"""Standalone WP03 integrity verifier and aggregate-only summary reporter."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wp03.verifier import verify_wp03


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True, help="WP03 output directory to verify")
    p.add_argument(
        "--summary",
        action="store_true",
        help="Print aggregate-only WP03 metrics after verification passes",
    )
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = args.output_dir.resolve()
    result = verify_wp03(out_dir)
    print(json.dumps(result))
    if result["passed"] and args.summary:
        t09 = pd.read_csv(out_dir / "tables" / "T09_development_discrimination_ci.csv")
        t10 = pd.read_csv(out_dir / "tables" / "T10_calibration_metrics_before_after.csv")
        t11 = pd.read_csv(out_dir / "tables" / "T11_paired_model_comparisons.csv")
        t14 = pd.read_csv(out_dir / "tables" / "T14_final_development_candidate_assessment.csv")

        print("\n=== T09: Development Discrimination (Uncalibrated, 95% Conditional Bootstrap CI) ===")
        print(
            t09[
                [
                    "candidate_id",
                    "wp02_experiment_id",
                    "n",
                    "events",
                    "average_precision",
                    "ap_ci_95_lower",
                    "ap_ci_95_upper",
                    "auroc",
                    "auroc_ci_95_lower",
                    "auroc_ci_95_upper",
                    "brier",
                ]
            ].to_string(index=False)
        )
        print("\n=== T10: Calibration Summary (Uncalibrated & Track A Nested) ===")
        t10_sub = t10[t10["state_key"].isin(["uncalibrated", "nested_sigmoid", "nested_isotonic"])]
        print(
            t10_sub[
                [
                    "candidate_id",
                    "state_key",
                    "brier",
                    "log_loss",
                    "calibration_intercept",
                    "calibration_slope",
                    "ece_descriptive_only",
                ]
            ].to_string(index=False)
        )
        print("\n=== T11: Primary Reference Paired Comparisons (Uncalibrated AP & AUROC) ===")
        t11_sub = t11[
            (t11["state_key"] == "uncalibrated")
            & (t11["is_primary_reference"])
            & (t11["metric"].isin(["average_precision", "auroc"]))
        ]
        print(
            t11_sub[
                [
                    "pair_id",
                    "metric",
                    "point_diff",
                    "ci_lower",
                    "ci_upper",
                    "ci_excludes_zero",
                    "exploratory_p_holm_primary4",
                ]
            ].to_string(index=False)
        )
        print("\n=== T14: Final Development Assessment & WP04 Handoff ===")
        print(
            t14[
                [
                    "candidate_id",
                    "exploratory_ap_rank",
                    "recommended_calibration_method",
                    "wp04_disposition",
                    "final_holdout_status",
                ]
            ].to_string(index=False)
        )
        print(f"\nWP04 handoff JSON: {out_dir / 'wp04_handoff' / 'wp04_handoff.json'}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
