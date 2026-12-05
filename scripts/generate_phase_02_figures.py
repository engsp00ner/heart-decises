"""Standalone script to regenerate Phase 02 descriptive figures from dataset_inspection.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset_inspection.figures import generate_descriptive_figures
from dataset_inspection.governance import RestrictedSafeLogger, enforce_offline_runtime, sanitize_exception


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for figure regeneration."""
    parser = argparse.ArgumentParser(
        description="Regenerate Phase 02 descriptive figures from dataset_inspection.json."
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
        help="Directory where PNG and SVG figures should be written.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="PNG export resolution in DPI (minimum 300).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Load dataset_inspection.json and regenerate figures offline."""
    args = build_parser().parse_args(argv)
    enforce_offline_runtime()
    try:
        payload = json.loads(args.inspection_json.read_text(encoding="utf-8"))
        mode = payload.get("governance", {}).get("data_mode", "restricted_local")
        logger = RestrictedSafeLogger(
            data_mode=mode,
            quiet_console=(mode == "restricted_local"),
        )
        written = generate_descriptive_figures(
            payload,
            args.output_dir,
            dpi=max(300, args.dpi),
            formats=("png", "svg"),
            logger=logger,
        )
    except Exception as exc:  # noqa: BLE001
        print(sanitize_exception(exc, "Figure regeneration failed"), file=sys.stderr)
        return 1

    print(f"Generated {len(written)} figure files in {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
