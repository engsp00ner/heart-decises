"""Standalone script to regenerate local Markdown & CSV reports from dataset_inspection.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset_inspection.governance import RestrictedSafeLogger, sanitize_exception
from dataset_inspection.reporting import generate_local_reports
from dataset_inspection.tables import generate_descriptive_tables


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for report regeneration."""
    parser = argparse.ArgumentParser(
        description="Regenerate Phase 02 reports and CSV tables from dataset_inspection.json."
    )
    parser.add_argument(
        "--inspection-json",
        type=Path,
        required=True,
        help="Path to existing dataset_inspection.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where Markdown and CSV reports should be written.",
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=None,
        help="Optional directory to also regenerate Tables 1-8 CSVs.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Load dataset_inspection.json and regenerate report artifacts."""
    args = build_parser().parse_args(argv)
    try:
        payload = json.loads(args.inspection_json.read_text(encoding="utf-8"))
        mode = payload.get("governance", {}).get("data_mode", "restricted_local")
        logger = RestrictedSafeLogger(
            data_mode=mode,
            quiet_console=(mode == "restricted_local"),
        )
        generate_local_reports(payload, args.output_dir, logger)
        if args.tables_dir is not None:
            generate_descriptive_tables(payload, args.tables_dir, logger)
    except Exception as exc:  # noqa: BLE001
        print(sanitize_exception(exc, "Report regeneration failed"), file=sys.stderr)
        return 1

    print(f"Reports regenerated in {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
