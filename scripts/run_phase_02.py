"""Single documented CLI entry point for Phase 02 Dataset Inspection and Validation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset_inspection.config import load_config
from dataset_inspection.governance import RestrictedDataError, sanitize_exception
from dataset_inspection.pipeline import run_phase_02_pipeline


def build_parser() -> argparse.ArgumentParser:
    """Build command-line parser for run_phase_02.py."""
    parser = argparse.ArgumentParser(
        description="Run Phase 02 offline dataset inspection and validation pipeline."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "phase_02.yaml",
        help="Path to Phase 02 YAML configuration file.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional override for input dataset directory (useful for external protected paths).",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=None,
        help="Optional override for output reports directory.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Optional override for output tables/figures directory.",
    )
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Skip generating descriptive figures.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the Phase 02 inspection pipeline safely and exit with status code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    overrides: dict[str, object] = {}
    if args.data_dir is not None:
        overrides["data_dir"] = str(args.data_dir)
    if args.reports_dir is not None:
        overrides["reports_dir"] = str(args.reports_dir)
    if args.results_dir is not None:
        overrides["results_dir"] = str(args.results_dir)
    if args.no_figures:
        overrides["generate_figures"] = False

    try:
        config = load_config(args.config, overrides=overrides)
        result = run_phase_02_pipeline(config)
    except RestrictedDataError as exc:
        print(f"GOVERNANCE ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print(sanitize_exception(exc, "Phase 02 execution failed"), file=sys.stderr)
        return 1

    print(
        f"SUCCESS: Reports written to {config.reports_dir} | "
        f"Tables/Figures written to {config.results_dir} | "
        f"Inputs unmodified: {result['immutability_check']['inputs_unmodified']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
