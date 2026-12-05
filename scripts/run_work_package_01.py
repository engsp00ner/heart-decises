"""Coordinated Stage 2 CLI: Validate approval, freeze cohorts/features, run Phase 04 & 05, and verify WP01."""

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
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from cohort_definition.approval import finalize_scientific_approval_and_freeze
from cohort_definition.governance import RestrictedDataError, sanitize_exception
from cohort_definition.leakage_firewall import LeakageFirewallError
from exploratory_analysis.config import load_phase_05_config
from exploratory_analysis.pipeline import run_phase_05_pipeline
from preprocessing.approval_gate import ApprovalGateError, verify_scientific_approval_and_freeze
from preprocessing.config import load_phase_04_config
from preprocessing.pipeline import run_phase_04_pipeline
from preprocessing.splitting import HoldoutAccessViolationError
from preprocessing.wp02_handoff import generate_wp01_final_artifacts, generate_wp02_experiment_registry
from verify_work_package_01 import verify_wp01_output_directory


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for run_work_package_01.py."""
    parser = argparse.ArgumentParser(
        description="Run Stage 2 coordinated WP01 workflow (freeze -> Phase 04 -> Phase 05 -> WP02 handoff)."
    )
    parser.add_argument("--data-dir", type=Path, required=True, help="Protected raw dataset directory.")
    parser.add_argument("--phase03-dir", type=Path, required=True, help="Phase 03 corrected output directory.")
    parser.add_argument("--output-dir", type=Path, required=True, help="WP01 output directory.")
    parser.add_argument("--phase04-config", type=Path, default=PROJECT_ROOT / "configs" / "phase_04.yaml")
    parser.add_argument("--phase05-config", type=Path, default=PROJECT_ROOT / "configs" / "phase_05.yaml")
    parser.add_argument("--signed-approval", type=Path, default=None)
    parser.add_argument("--decisions-csv", type=Path, default=None)
    parser.add_argument("--feature-register-csv", type=Path, default=None)
    parser.add_argument("--protocol-version", type=str, default=None)
    parser.add_argument("--revision-reason", type=str, default="")
    parser.add_argument("--synthetic-test-approval", action="store_true")
    parser.add_argument("--no-figures", action="store_true")
    return parser


def _read_source_initial_count(phase03_dir: Path) -> int | None:
    ex_path = phase03_dir / "reports" / "cohort_exclusion_log.csv"
    if not ex_path.is_file():
        return None
    df = pd.read_csv(ex_path)
    if len(df) > 0 and "n_evaluated" in df.columns:
        return int(df["n_evaluated"].iloc[0])
    return None


def main(argv: list[str] | None = None) -> int:
    """Execute coordinated WP01 Stage 2 pipeline with fail-closed gates and safe resumption."""
    args = build_parser().parse_args(argv)
    overrides = {
        "data_dir": str(args.data_dir),
        "output_dir": str(args.output_dir),
        "wp01_dir": str(args.output_dir),
    }

    try:
        p4_cfg = load_phase_04_config(args.phase04_config, overrides=overrides)
        p5_overrides = dict(overrides)
        if args.no_figures:
            p5_overrides["generate_figures"] = False
        p5_cfg = load_phase_05_config(args.phase05_config, overrides=p5_overrides)

        frozen_manifest_path = args.output_dir.resolve() / "frozen" / "frozen_dataset_manifest.json"
        explicit_approval_passed = (
            args.signed_approval is not None
            or (args.decisions_csv is not None and args.feature_register_csv is not None)
            or args.synthetic_test_approval
        )
        if not frozen_manifest_path.is_file() or explicit_approval_passed:
            finalize_scientific_approval_and_freeze(
                data_dir=args.data_dir,
                phase03_dir=args.phase03_dir,
                output_dir=args.output_dir,
                governance=p4_cfg.governance,
                project_root=PROJECT_ROOT,
                signed_submission_json=args.signed_approval,
                decisions_csv=args.decisions_csv,
                feature_register_csv=args.feature_register_csv,
                protocol_version=args.protocol_version,
                revision_reason=args.revision_reason,
                synthetic_test_approval=args.synthetic_test_approval,
            )

        # Verify freeze & approval strictly before proceeding
        app_ver = verify_scientific_approval_and_freeze(args.output_dir, p4_cfg.governance)

        # Phase 04 splitting & preprocessing
        run_phase_04_pipeline(p4_cfg)

        # Phase 05 development-only EDA & statistical analysis
        source_n = _read_source_initial_count(args.phase03_dir.resolve())
        p5_res = run_phase_05_pipeline(p5_cfg, source_population_count=source_n)

        # WP02 experiment registry & WP01 final handoff
        phase04_dir = args.output_dir.resolve() / "phase_04"
        split_manifest = json.loads((phase04_dir / "split_manifest.json").read_text(encoding="utf-8"))
        fold_registry = json.loads((phase04_dir / "fold_registry.json").read_text(encoding="utf-8"))
        leakage_report = json.loads((phase04_dir / "leakage_verification_report.json").read_text(encoding="utf-8"))

        reg_path = generate_wp02_experiment_registry(
            wp01_dir=args.output_dir.resolve(),
            frozen_manifest=app_ver["frozen_manifest"],
            split_manifest=split_manifest,
            fold_registry=fold_registry,
            class_dist=p5_res["class_distribution"],
        )
        generate_wp01_final_artifacts(
            wp01_dir=args.output_dir.resolve(),
            approval_manifest=app_ver["approval_manifest"],
            frozen_manifest=app_ver["frozen_manifest"],
            split_manifest=split_manifest,
            fold_registry=fold_registry,
            leakage_report=leakage_report,
            class_dist=p5_res["class_distribution"],
            registry_path=reg_path,
            immutability_check=p5_res["immutability_check"],
        )

        ver = verify_wp01_output_directory(
            args.output_dir.resolve(),
            check_figures=not args.no_figures,
            expected_data_mode=p4_cfg.governance.data_mode,
        )
        if not ver["passed"]:
            raise RuntimeError(f"WP01 final verification failed: {ver['errors']}")
    except (RestrictedDataError, LeakageFirewallError, ApprovalGateError, HoldoutAccessViolationError) as exc:
        print(f"GOVERNANCE/GATE ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print(sanitize_exception(exc, "WP01 execution failed"), file=sys.stderr)
        return 1

    print(
        f"SUCCESS: WP01 complete and verified under {args.output_dir} | "
        f"WP02 experiment registry ready | Inputs unmodified: {p5_res['immutability_check']['inputs_unmodified']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
