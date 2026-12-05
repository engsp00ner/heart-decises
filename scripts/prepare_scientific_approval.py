"""Stage 1 CLI: Verify Phase 03 artifacts and prepare consolidated offline researcher approval package."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cohort_definition.approval import prepare_scientific_approval_package
from cohort_definition.config import Phase03GovernanceConfig
from cohort_definition.governance import RestrictedDataError, sanitize_exception
from cohort_definition.leakage_firewall import LeakageFirewallError


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for prepare_scientific_approval.py."""
    parser = argparse.ArgumentParser(
        description="Prepare consolidated offline scientific approval package for Phase 03 finalization."
    )
    parser.add_argument("--data-dir", type=Path, required=True, help="Protected raw dataset directory.")
    parser.add_argument("--phase03-dir", type=Path, required=True, help="Phase 03 corrected output directory.")
    parser.add_argument("--output-dir", type=Path, required=True, help="WP01 output directory.")
    parser.add_argument(
        "--data-mode",
        choices=("restricted_local", "synthetic"),
        default="restricted_local",
        help="Execution governance mode (default: restricted_local).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute Stage 1 scientific approval preparation safely."""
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
        res = prepare_scientific_approval_package(
            data_dir=args.data_dir,
            phase03_dir=args.phase03_dir,
            output_dir=args.output_dir,
            governance=governance,
            project_root=PROJECT_ROOT,
        )
    except (RestrictedDataError, LeakageFirewallError) as exc:
        print(f"GOVERNANCE/FIREWALL ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print(sanitize_exception(exc, "Approval package preparation failed"), file=sys.stderr)
        return 1

    print(
        f"SUCCESS: Offline approval package created at {res['approval_package_dir']} | "
        f"Review HTML: {res['review_html_path']} | Inputs unmodified: {res['immutability_check']['inputs_unmodified']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
