"""CLI entry point for Phase 04 Patient-Level Splitting and Leakage-Safe Preprocessing."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cohort_definition.governance import RestrictedDataError, sanitize_exception
from cohort_definition.leakage_firewall import LeakageFirewallError
from preprocessing.approval_gate import ApprovalGateError
from preprocessing.config import load_phase_04_config
from preprocessing.pipeline import run_phase_04_pipeline
from preprocessing.splitting import HoldoutAccessViolationError


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for run_phase_04.py."""
    parser = argparse.ArgumentParser(description="Run Phase 04 patient-level splitting and preprocessing.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "phase_04.yaml")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--wp01-dir", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute Phase 04 pipeline safely."""
    args = build_parser().parse_args(argv)
    overrides: dict[str, object] = {}
    if args.data_dir is not None:
        overrides["data_dir"] = str(args.data_dir)
    if args.output_dir is not None:
        overrides["output_dir"] = str(args.output_dir)
    if args.wp01_dir is not None:
        overrides["wp01_dir"] = str(args.wp01_dir)
    elif args.output_dir is not None:
        overrides["wp01_dir"] = str(args.output_dir)

    try:
        config = load_phase_04_config(args.config, overrides=overrides)
        res = run_phase_04_pipeline(config)
    except (RestrictedDataError, LeakageFirewallError, ApprovalGateError, HoldoutAccessViolationError) as exc:
        print(f"GOVERNANCE/GATE ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print(sanitize_exception(exc, "Phase 04 execution failed"), file=sys.stderr)
        return 1

    print(
        f"SUCCESS: Phase 04 completed under {res['phase04_dir']} | "
        f"Leakage passed: {res['leakage_passed']} | Inputs unmodified: {res['immutability_check']['inputs_unmodified']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
