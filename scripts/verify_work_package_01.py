"""Standalone verifier for all WP01 deliverables, approval gates, frozen hashes, splits, and outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cohort_definition.config import Phase03GovernanceConfig
from exploratory_analysis.figures import EXPECTED_FIGURE_STEMS
from exploratory_analysis.tables import TABLE_FILENAMES
from preprocessing.approval_gate import verify_scientific_approval_and_freeze


def verify_wp01_output_directory(
    output_dir: Path,
    *,
    check_figures: bool = True,
    expected_data_mode: str | None = None,
) -> dict[str, Any]:
    """Verify every required WP01 artifact, frozen hash, holdout lock, table, figure, and WP02 registry."""
    output_dir = output_dir.resolve()
    errors: list[str] = []

    req_files = [
        "approval/scientific_approval_manifest.json",
        "approval/clinical_feature_approval_register.csv",
        "approval/FINAL_RESEARCH_DECISIONS.md",
        "frozen/frozen_dataset_manifest.json",
        "phase_04/split_manifest.json",
        "phase_04/fold_registry.json",
        "phase_04/feature_type_register.csv",
        "phase_04/preprocessing_specification.json",
        "phase_04/preprocessing_validation_report.md",
        "phase_04/leakage_verification_report.json",
        "phase_04/splits/development/cohort_A_development.csv",
        "phase_04/splits/holdout_sealed/cohort_A_holdout.csv",
        "phase_04/splits/holdout_sealed/holdout_access_policy.json",
        "phase_05/exploratory_analysis_report.md",
        "phase_05/clinical_characteristics_table.csv",
        "phase_05/descriptive_statistics.csv",
        "phase_05/univariate_analysis.csv",
        "phase_05/effect_sizes.csv",
        "phase_05/missingness_summary.csv",
        "phase_05/correlation_summary.csv",
        "WORK_PACKAGE_01_FINAL_REPORT.md",
        "execution_manifest.json",
        "STEP_06_HANDOFF.md",
        "baseline_experiment_registry.yaml",
    ]
    for rel in req_files:
        p = output_dir / rel
        if not p.is_file() or p.stat().st_size == 0:
            errors.append(f"Missing or empty required deliverable: {p}")

    for fname in TABLE_FILENAMES.values():
        p = output_dir / "phase_05" / "tables" / fname
        if not p.is_file() or p.stat().st_size == 0:
            errors.append(f"Missing or empty Phase 05 table: {p}")

    if check_figures:
        for stem in EXPECTED_FIGURE_STEMS:
            for ext in ("png", "svg"):
                p = output_dir / "phase_05" / "figures" / f"{stem}.{ext}"
                if not p.is_file() or p.stat().st_size == 0:
                    errors.append(f"Missing or empty Phase 05 figure: {p}")

    # Verify scientific approval & frozen artifact hashes
    if (output_dir / "approval" / "scientific_approval_manifest.json").is_file():
        app = json.loads((output_dir / "approval" / "scientific_approval_manifest.json").read_text(encoding="utf-8"))
        mode = expected_data_mode or str(app.get("data_mode", "restricted_local"))
        gov = Phase03GovernanceConfig(
            data_mode=mode,
            fail_closed_isolation=False,
            reject_cloud_sync_paths=False,
            allow_workspace_override=True,
        )
        try:
            verify_scientific_approval_and_freeze(output_dir, gov)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Approval/freeze gate verification failed: {exc}")

    # Verify split manifest & holdout protection
    sm_path = output_dir / "phase_04" / "split_manifest.json"
    if sm_path.is_file():
        sm = json.loads(sm_path.read_text(encoding="utf-8"))
        if sm.get("holdout_sealed") is not True or sm.get("holdout_feature_statistics_exposed") is not False:
            errors.append("split_manifest.json failed holdout sealing invariant.")
        if not sm.get("cohort_A", {}).get("overlap_verification", {}).get("passed"):
            errors.append("Cohort A patient-level split overlap verification failed.")

    lv_path = output_dir / "phase_04" / "leakage_verification_report.json"
    if lv_path.is_file():
        lv = json.loads(lv_path.read_text(encoding="utf-8"))
        if lv.get("overall_passed") is not True:
            errors.append("Phase 04 leakage_verification_report.json reported failure.")

    reg_path = output_dir / "baseline_experiment_registry.yaml"
    if reg_path.is_file():
        reg = yaml.safe_load(reg_path.read_text(encoding="utf-8"))
        if reg.get("holdout_policy", {}).get("holdout_access_allowed_in_wp02") is not False:
            errors.append("baseline_experiment_registry.yaml must block holdout access in WP02.")

    return {
        "output_dir": str(output_dir),
        "passed": len(errors) == 0,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    """Run standalone WP01 verification CLI."""
    parser = argparse.ArgumentParser(description="Verify generated WP01 deliverables and integrity invariants.")
    parser.add_argument("--output-dir", type=Path, required=True, help="WP01 output directory.")
    parser.add_argument("--no-figures", action="store_true", help="Skip figure existence checks.")
    parser.add_argument(
        "--data-mode",
        choices=("restricted_local", "synthetic"),
        default=None,
        help="Optional explicit governance mode assertion.",
    )
    args = parser.parse_args(argv)

    res = verify_wp01_output_directory(
        args.output_dir,
        check_figures=not args.no_figures,
        expected_data_mode=args.data_mode,
    )
    if not res["passed"]:
        for err in res["errors"]:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(f"VERIFIED: All WP01 artifacts, frozen hashes, splits, tables, and figures passed in {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
