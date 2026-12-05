"""Authorized offline WP03 entry point. Autonomous execution is synthetic-only."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wp03.pipeline import run_wp03


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wp01-dir", type=Path, required=True, help="Verified WP01 output directory")
    p.add_argument("--wp02-dir", type=Path, required=True, help="Verified WP02 output directory")
    p.add_argument("--output-dir", type=Path, required=True, help="Target WP03 output directory")
    p.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "work_package_03.json",
        help="WP03 configuration JSON path",
    )
    p.add_argument("--data-mode", choices=["synthetic", "restricted_local"], required=True)
    p.add_argument(
        "--authorized-offline",
        action="store_true",
        help="Human attestation required for actual protected execution",
    )
    p.add_argument("--resume", action="store_true", help="Resume from verified WP03 checkpoints")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.data_mode == "restricted_local" and not args.authorized_offline:
        raise SystemExit("Actual execution requires human-controlled --authorized-offline")
    try:
        run_wp03(
            args.wp01_dir.resolve(),
            args.wp02_dir.resolve(),
            args.output_dir.resolve(),
            args.config.resolve(),
            args.data_mode,
            resume=args.resume,
        )
    except Exception as exc:
        if args.data_mode == "synthetic":
            raise
        print(
            f"WP03 failed ({type(exc).__name__}); investigate locally without exporting protected artifacts.",
            file=sys.stderr,
        )
        return 1
    print("WP03 execution finished. Run standalone verifier before interpreting results.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
