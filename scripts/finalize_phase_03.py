"""Stage 2a CLI: Validate genuine scientific approval and create immutable frozen cohorts and feature sets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cohort_definition.approval import finalize_scientific_approval_and_freeze
from cohort_definition.config import Phase03GovernanceConfig
from cohort_definition.governance import RestrictedDataError, sanitize_exception
from cohort_definition.leakage_firewall import LeakageFirewallError


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for finalize_phase_03.py."""
    parser = argparse.ArgumentParser(
        description="Finalize genuine researcher scientific approval and freeze cohorts & feature sets."
    )
    parser.add_argument("--data-dir", type=Path, required=True, help="Protected raw dataset directory.")
    parser.add_argument("--phase03-dir", type=Path, required=True, help="Phase 03 corrected output directory.")
    parser.add_argument("--output-dir", type=Path, required=True, help="WP01 output directory.")
    parser.add_argument(
        "--signed-approval",
        type=Path,
        default=None,
        help="Path to signed_approval_submission.json exported from scientific_approval_review.html.",
    )
    parser.add_argument(
        "--decisions-csv",
        type=Path,
        default=None,
        help="Optional signed research_decisions CSV (if not using --signed-approval JSON).",
    )
    parser.add_argument(
        "--feature-register-csv",
        type=Path,
        default=None,
        help="Optional signed clinical_feature_approval_register CSV (paired with --decisions-csv).",
    )
    parser.add_argument("--protocol-version", type=str, default=None, help="Immutable version tag (default v1.0).")
    parser.add_argument("--revision-reason", type=str, default="", help="Required reason when bumping version.")
    parser.add_argument(
        "--data-mode",
        choices=("restricted_local", "synthetic"),
        default="restricted_local",
        help="Execution governance mode (default: restricted_local).",
    )
    parser.add_argument(
        "--synthetic-test-approval",
        action="store_true",
        help="Automated synthetic test sign-off ONLY (strictly rejected in restricted_local mode).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute Phase 03 finalization and immutable freeze."""
    args = build_parser().parse_args(argv)
    is_restricted = args.data_mode == "restricted_local"
    governance = Phase03GovernanceConfig(
        data_mode=args.data_mode,
        quiet_console=is_restricted,
        allow_raw_value_logging=False,
        require_input_immutability_check=True,
        fail_closed_isolation=is_restricted,
        reject_cloud_sync_paths=is_restricted,
        allow_workspace_override=not is_restricted,
    )

    try:
        res = finalize_scientific_approval_and_freeze(
            data_dir=args.data_dir,
            phase03_dir=args.phase03_dir,
            output_dir=args.output_dir,
            governance=governance,
            project_root=PROJECT_ROOT,
            signed_submission_json=args.signed_approval,
            decisions_csv=args.decisions_csv,
            feature_register_csv=args.feature_register_csv,
            protocol_version=args.protocol_version,
            revision_reason=args.revision_reason,
            synthetic_test_approval=args.synthetic_test_approval,
        )
    except (RestrictedDataError, LeakageFirewallError) as exc:
        print(f"GOVERNANCE/FIREWALL ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print(sanitize_exception(exc, "Phase 03 finalization failed"), file=sys.stderr)
        return 1

    print(
        f"SUCCESS: Frozen dataset version={res['dataset_version']} | "
        f"FS-A={res['approved_fs_a_count']} | FS-B={res['approved_fs_b_count']} | "
        f"Inputs unmodified: {res['immutability_check']['inputs_unmodified']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
