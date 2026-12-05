"""CLI entry point for Phase 05 Development-Only Exploratory and Statistical Analysis."""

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
from exploratory_analysis.config import load_phase_05_config
from exploratory_analysis.pipeline import run_phase_05_pipeline
from preprocessing.approval_gate import ApprovalGateError
from preprocessing.splitting import HoldoutAccessViolationError


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for run_phase_05.py."""
    parser = argparse.ArgumentParser(description="Run Phase 05 development-only EDA and statistical analysis.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "phase_05.yaml")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--wp01-dir", type=Path, default=None)
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--source-population-count", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute Phase 05 pipeline safely."""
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
    if args.no_figures:
        overrides["generate_figures"] = False

    try:
        config = load_phase_05_config(args.config, overrides=overrides)
        res = run_phase_05_pipeline(config, source_population_count=args.source_population_count)
    except (RestrictedDataError, LeakageFirewallError, ApprovalGateError, HoldoutAccessViolationError) as exc:
        print(f"GOVERNANCE/GATE ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print(sanitize_exception(exc, "Phase 05 execution failed"), file=sys.stderr)
        return 1

    print(
        f"SUCCESS: Phase 05 completed under {res['phase05_dir']} | "
        f"Tables={len(res['written_tables'])} | Figures={len(res['written_figures'])} | "
        f"Inputs unmodified: {res['immutability_check']['inputs_unmodified']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
