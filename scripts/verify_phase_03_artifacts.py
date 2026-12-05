"""Standalone verifier for generated Phase 03 cohorts, feature sets, reports, tables, and figures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cohort_definition.leakage_firewall import is_hard_prohibited_column
from cohort_definition.reporting import REPORT_FILENAMES
from cohort_definition.tables import TABLE_FILENAMES

EXPECTED_FEATURE_SETS = (
    "FS_A_minimal_admission_baseline.json",
    "FS_B_admission_day_clinical.json",
    "FS_C_extended_conditional_clinical.json",
    "FS_M_medication_deferred.json",
)

EXPECTED_FIGURE_STEMS = (
    "fig_01_cohort_flow_diagram",
    "fig_02_candidate_cohort_size_comparison",
    "fig_03_outcome_prevalence_by_cohort",
    "fig_04_clinical_feature_category_distribution",
    "fig_05_feature_eligibility_distribution",
    "fig_06_feature_exclusion_reasons",
    "fig_07_prediction_time_and_horizon_timeline",
    "fig_08_feature_availability_timing_summary",
)


def verify_output_directory(output_dir: Path, *, check_figures: bool = True) -> dict[str, object]:
    """Verify completeness, leakage invariants, and pending approval gates in Phase 03 outputs."""
    errors: list[str] = []

    for fname in ("cohort_A_candidate.csv", "cohort_B_candidate.csv", "cohort_C_candidate.csv"):
        p = output_dir / "cohorts" / fname
        if not p.is_file():
            errors.append(f"Missing cohort file: {p}")
        else:
            df = pd.read_csv(p, dtype=str)
            pred_cols = [
                c
                for c in df.columns
                if c not in {"inpatient.number", "re.admission.within.28.days"}
            ]
            bad = [c for c in pred_cols if is_hard_prohibited_column(c)]
            if bad:
                errors.append(f"Prohibited columns present in {fname}: {bad}")
            if df["inpatient.number"].duplicated().any():
                errors.append(f"Duplicate patient IDs found in {fname}")

    for fname in EXPECTED_FEATURE_SETS:
        p = output_dir / "feature_sets" / fname
        if not p.is_file():
            errors.append(f"Missing feature set file: {p}")
        else:
            data = json.loads(p.read_text(encoding="utf-8"))
            if data.get("ready_for_actual_modeling") is not False:
                errors.append(
                    f"Candidate feature set {fname} must have ready_for_actual_modeling=false before researcher approval."
                )
            for col in data.get("allowlist_columns", []):
                if is_hard_prohibited_column(col):
                    errors.append(f"Prohibited column in {fname}: {col}")

    for fname in REPORT_FILENAMES:
        p = output_dir / "reports" / fname
        if not p.is_file():
            errors.append(f"Missing report file: {p}")

    for fname in TABLE_FILENAMES.values():
        p = output_dir / "tables" / fname
        if not p.is_file():
            errors.append(f"Missing table file: {p}")

    if check_figures:
        for stem in EXPECTED_FIGURE_STEMS:
            for ext in ("png", "svg"):
                p = output_dir / "figures" / f"{stem}.{ext}"
                if not p.is_file() or p.stat().st_size == 0:
                    errors.append(f"Missing or empty figure file: {p}")

    return {
        "output_dir": str(output_dir),
        "passed": len(errors) == 0,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    """Run Phase 03 output artifact verification."""
    parser = argparse.ArgumentParser(description="Verify generated Phase 03 output artifacts.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Phase 03 output directory.")
    parser.add_argument("--no-figures", action="store_true", help="Skip checking figure files.")
    args = parser.parse_args(argv)

    result = verify_output_directory(args.output_dir.resolve(), check_figures=not args.no_figures)
    if not result["passed"]:
        for err in result["errors"]:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(f"VERIFIED: All Phase 03 output artifacts validated cleanly in {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
