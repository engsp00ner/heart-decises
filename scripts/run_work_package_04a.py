"""Authorized offline WP04-A entry point. Autonomous execution is synthetic-only."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wp04a.pipeline import run_wp04a


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wp01-dir", type=Path, required=True, help="Verified WP01 output directory")
    p.add_argument("--wp02-dir", type=Path, required=True, help="Verified WP02 output directory")
    p.add_argument("--wp03-dir", type=Path, required=True, help="Verified WP03 output directory")
    p.add_argument("--output-dir", type=Path, required=True, help="Target WP04-A output directory")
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
    p.add_argument("--resume", action="store_true", help="Resume from verified WP04-A checkpoints")
    p.add_argument(
        "--signed-timing-approval",
        type=Path,
        default=None,
        help="Optional signed human timing approval JSON path",
    )
    p.add_argument(
        "--signed-freeze-approval",
        type=Path,
        default=None,
        help="Optional signed human freeze approval JSON path",
    )
    p.add_argument(
        "--execute-timing-safe-sensitivity",
        action="store_true",
        help="Run v1.1-timing-safe dev sensitivity if --signed-timing-approval is provided",
    )
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.data_mode == "restricted_local" and not args.authorized_offline:
        raise SystemExit("Actual execution requires human-controlled --authorized-offline")
    try:
        run_wp04a(
            args.wp01_dir.resolve(),
            args.wp02_dir.resolve(),
            args.wp03_dir.resolve(),
            args.output_dir.resolve(),
            args.config.resolve(),
            args.data_mode,
            resume=args.resume,
            signed_timing_approval_path=(
                args.signed_timing_approval.resolve() if args.signed_timing_approval else None
            ),
            signed_freeze_approval_path=(
                args.signed_freeze_approval.resolve() if args.signed_freeze_approval else None
            ),
            execute_timing_safe_sensitivity=bool(args.execute_timing_safe_sensitivity),
        )
    except Exception as exc:
        if args.data_mode == "synthetic":
            raise
        print(
            f"WP04-A failed ({type(exc).__name__}); investigate locally without exporting protected artifacts.",
            file=sys.stderr,
        )
        return 1
    print("WP04-A execution finished. Run standalone verifier before interpreting results.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
