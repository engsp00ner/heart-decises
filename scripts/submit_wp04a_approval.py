"""Offline scientific timing review, human approval submission, and freeze manifest generator for WP04-A."""

import argparse
import sys
import webbrowser
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wp04a.io_utils import read_json, write_json
from wp04a.pipeline import run_wp04a
from wp04a.verifier import _locate_wp01_wp02_wp03


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True, help="Completed WP04-A output directory")
    p.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "work_package_04a.json",
        help="WP04-A configuration JSON path",
    )
    p.add_argument("--data-mode", choices=["synthetic", "restricted_local"], required=True)
    p.add_argument(
        "--authorized-offline",
        action="store_true",
        help="Human attestation required for actual protected execution",
    )
    p.add_argument(
        "--show-review-package",
        action="store_true",
        help="Print paths to the offline clinical timing and freeze review artifacts",
    )
    p.add_argument(
        "--open-browser",
        action="store_true",
        help="Open offline review HTML locally in the default browser",
    )
    p.add_argument(
        "--signed-timing-approval",
        type=Path,
        default=None,
        help="Signed human timing approval JSON path",
    )
    p.add_argument(
        "--signed-freeze-approval",
        type=Path,
        default=None,
        help="Signed human final model freeze approval JSON path",
    )
    p.add_argument(
        "--execute-timing-safe-sensitivity",
        action="store_true",
        help="Execute separate v1.1-timing-safe development sensitivity after timing approval",
    )
    p.add_argument(
        "--generate-freeze-package",
        action="store_true",
        help="Regenerate freeze package and refresh WP04-A manifest after applying approvals",
    )
    p.add_argument(
        "--synthetic-test-approval",
        action="store_true",
        help="Automated synthetic test approval ONLY (strictly rejected in restricted_local mode)",
    )
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = args.output_dir.resolve()
    if args.data_mode == "restricted_local":
        if not args.authorized_offline:
            raise SystemExit("Actual approval operations require human-controlled --authorized-offline")
        if args.synthetic_test_approval:
            raise SystemExit("GOVERNANCE ABORT: --synthetic-test-approval is strictly prohibited in restricted_local mode.")

    if args.show_review_package:
        app_dir = out_dir / "approval_package"
        html_p = app_dir / "wp04a_scientific_review.html"
        print(f"Review HTML: {html_p}")
        print(f"Timing template CSV: {app_dir / 'timing_approval_template.csv'}")
        print(f"Freeze template JSON: {app_dir / 'freeze_approval_template.json'}")
        print(f"Instructions: {app_dir / 'APPROVAL_AND_FREEZE_INSTRUCTIONS.md'}")
        if args.open_browser and html_p.is_file():
            webbrowser.open(html_p.as_uri())
        if not (args.signed_timing_approval or args.signed_freeze_approval or args.generate_freeze_package or args.synthetic_test_approval):
            return 0

    timing_path = args.signed_timing_approval.resolve() if args.signed_timing_approval else None
    freeze_path = args.signed_freeze_approval.resolve() if args.signed_freeze_approval else None

    if args.synthetic_test_approval:
        if args.data_mode != "synthetic":
            raise SystemExit("Synthetic test approval permitted only in synthetic mode.")
        e14 = read_json(out_dir / "timing_audit" / "e14_timing_audit_report.json")
        syn_dir = out_dir / "approval_package" / "synthetic_submitted"
        syn_dir.mkdir(parents=True, exist_ok=True)
        timing_path = syn_dir / "synthetic_timing_approval.json"
        freeze_path = syn_dir / "synthetic_freeze_approval.json"
        write_json(
            timing_path,
            {
                "reviewer_identity": "SYNTHETIC_TEST_HARNESS_NOT_HUMAN_CLINICAL_SIGN_OFF",
                "approval_date": date.today().isoformat(),
                "synthetic_test_approval": True,
                "predictor_decisions": {
                    f: "RETAIN_WITH_RETROSPECTIVE_CAVEAT"
                    for f in e14.get("uncertain_or_insufficient_predictors", [])
                },
            },
        )
        write_json(
            freeze_path,
            {
                "reviewer_identity": "SYNTHETIC_TEST_HARNESS_NOT_HUMAN_CLINICAL_SIGN_OFF",
                "approval_date": date.today().isoformat(),
                "synthetic_test_approval": True,
                "approval_status": "APPROVED",
                "approved_primary_candidate": "C03",
                "approved_comparators": ["C01", "C02", "C04"],
                "approved_calibration_method": "sigmoid",
                "reviewer_notes": "Automated synthetic verification approval only.",
            },
        )

    provenance = read_json(out_dir / "provenance.json")
    wp01_dir, wp02_dir, wp03_dir = _locate_wp01_wp02_wp03(provenance)
    res = run_wp04a(
        wp01_dir,
        wp02_dir,
        wp03_dir,
        out_dir,
        args.config.resolve(),
        args.data_mode,
        resume=True,
        signed_timing_approval_path=timing_path,
        signed_freeze_approval_path=freeze_path,
        execute_timing_safe_sensitivity=bool(args.execute_timing_safe_sensitivity),
    )
    print(
        f"Updated WP04-A freeze package: decision_gate={res['decision_gate']} | "
        f"freeze_status={res['freeze_status']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
