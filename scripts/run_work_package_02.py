"""Authorized offline WP02 entry point. Autonomous use is synthetic-only."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from experiments.pipeline import run


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wp01-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--config', type=Path, default=ROOT / 'configs/work_package_02.json')
    p.add_argument('--data-mode', choices=['synthetic', 'restricted_local'], required=True)
    p.add_argument('--authorized-offline', action='store_true', help='Human attestation for actual protected execution')
    p.add_argument('--resume', action='store_true')
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.data_mode == 'restricted_local' and not args.authorized_offline:
        raise SystemExit('Actual execution requires human-controlled --authorized-offline')
    try:
        run(args.wp01_dir.resolve(), args.output_dir.resolve(), args.config.resolve(), args.data_mode, args.resume)
    except Exception as exc:
        # No patient values or traceback in restricted console output.
        if args.data_mode == 'synthetic':
            raise
        print(f'WP02 failed ({type(exc).__name__}); investigate locally without exporting protected artifacts.', file=sys.stderr)
        return 1
    print('WP02 execution finished. Run standalone verifier before interpreting results.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
