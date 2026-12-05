"""Deterministically regenerate all 8 WP04-A PNG (300 DPI) and SVG figures from saved tables."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wp04a.figures import generate_all_wp04a_figures
from wp04a.pipeline import refresh_wp04a_manifest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True, help="Completed WP04-A output directory")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = args.output_dir.resolve()
    names = generate_all_wp04a_figures(out_dir)
    if (out_dir / "manifest.json").is_file():
        refresh_wp04a_manifest(out_dir)
    print(f"Regenerated {len(names)} WP04-A PNG/SVG figure pairs cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
