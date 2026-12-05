"""Single documented CLI entry point for Phase 03 Cohort Definition and Clinical Feature Screening."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cohort_definition.config import load_phase_03_config
from cohort_definition.governance import RestrictedDataError, sanitize_exception
from cohort_definition.leakage_firewall import LeakageFirewallError
from cohort_definition.pipeline import run_phase_03_pipeline


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for run_phase_03.py."""
    parser = argparse.ArgumentParser(
        description="Run Phase 03 offline cohort definition and clinical feature screening pipeline."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "phase_03.yaml",
        help="Path to Phase 03 YAML configuration file.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Override input dataset directory (required to point outside workspace in restricted mode).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output artifacts directory (required to point outside workspace in restricted mode).",
    )
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Skip generating descriptive figures.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute Phase 03 pipeline safely with fail-closed governance error handling."""
    parser = build_parser()
    args = parser.parse_args(argv)

    overrides: dict[str, object] = {}
    if args.data_dir is not None:
        overrides["data_dir"] = str(args.data_dir)
    if args.output_dir is not None:
        overrides["output_dir"] = str(args.output_dir)
    if args.no_figures:
        overrides["generate_figures"] = False

    try:
        config = load_phase_03_config(args.config, overrides=overrides)
        result = run_phase_03_pipeline(config)
    except (RestrictedDataError, LeakageFirewallError) as exc:
        print(f"GOVERNANCE/FIREWALL ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print(sanitize_exception(exc, "Phase 03 execution failed"), file=sys.stderr)
        return 1

    print(
        f"SUCCESS: Phase 03 outputs written to {config.output_dir} | "
        f"Integrity passed: {result['integrity_verification']['overall_integrity_passed']} | "
        f"Inputs unmodified: {result['immutability_check']['inputs_unmodified']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
