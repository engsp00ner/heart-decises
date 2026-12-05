"""Deterministically regenerate all 12 WP03 PNG/SVG figures from saved result files."""

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wp03.figures import generate_all_figures


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True, help="WP03 output directory")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    output_dir = args.output_dir.resolve()
    with tempfile.TemporaryDirectory(prefix=".wp03_fig_regen_", dir=output_dir) as tmp_name:
        staging = Path(tmp_name).resolve()
        if not staging.is_relative_to(output_dir):
            raise ValueError("Figure regeneration staging must stay inside WP03 output directory")
        for rel in (
            "tables/T09_development_discrimination_ci.csv",
            "tables/T10_calibration_metrics_before_after.csv",
            "tables/T11_paired_model_comparisons.csv",
            "tables/T13_reduced_feature_selection_stability.csv",
            "tables/T14_final_development_candidate_assessment.csv",
            "discrimination/e08_roc_pr_curves.csv",
            "discrimination/e08_discrimination_summary.json",
            "calibration/e09_calibration_curves.csv",
            "decision_curves/e11_decision_curve_grid.csv",
        ):
            src = output_dir / rel
            dst = staging / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        generate_all_figures(staging)
        (output_dir / "figures").mkdir(parents=True, exist_ok=True)
        for fig_file in (staging / "figures").iterdir():
            shutil.copy2(fig_file, output_dir / "figures" / fig_file.name)
    print("Regenerated WP03 figures cleanly from saved result files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
