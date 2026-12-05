"""Phase 04 deterministic orchestrator: approval gate -> splits -> folds -> feature types -> validation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from cohort_definition.governance import (
    RestrictedDataError,
    RestrictedSafeLogger,
    enforce_offline_runtime,
    snapshot_input_checksums,
    validate_execution_isolation,
    verify_inputs_unmodified,
)
from dataset_inspection.config import compute_file_sha256
from preprocessing.approval_gate import (
    load_verified_frozen_cohort,
    verify_scientific_approval_and_freeze,
)
from preprocessing.config import Phase04Config
from preprocessing.feature_types import build_feature_type_register
from preprocessing.fold_registry import build_fold_registry
from preprocessing.pipeline_factory import export_preprocessing_specification
from preprocessing.splitting import (
    create_patient_level_splits,
    inherit_sensitivity_cohort_splits,
    load_development_dataset,
    write_split_manifest,
)
from preprocessing.validation import validate_preprocessing_pipeline


def run_phase_04_pipeline(config: Phase04Config) -> dict[str, Any]:
    """Execute Phase 04 end-to-end with fail-closed approval, hash, split, and leakage checks."""
    enforce_offline_runtime()
    project_root = (
        config.config_path.resolve().parent.parent
        if config.config_path is not None and config.config_path.parent.name == "configs"
        else Path.cwd().resolve()
    )

    isolation = validate_execution_isolation(
        config.data_dir, config.output_dir, project_root, config.governance
    )
    if config.governance.data_mode == "restricted_local" and config.wp01_dir != config.output_dir:
        validate_execution_isolation(
            config.wp01_dir, config.output_dir, project_root, config.governance
        )

    pre_files = sorted(
        (p for p in config.data_dir.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(config.data_dir).as_posix(),
    )
    before_checksums = snapshot_input_checksums(pre_files)

    logger = RestrictedSafeLogger(
        data_mode=config.governance.data_mode,
        quiet_console=config.governance.quiet_console,
        log_file=(config.output_dir / "phase_04" / "phase_04_execution.log")
        if config.governance.data_mode == "restricted_local"
        else None,
    )
    logger.info("GOVERNANCE", f"Phase 04 isolation verified={isolation['isolation_verified']}.")

    # 1. Hard scientific approval & frozen artifact hash gate
    approval_ver = verify_scientific_approval_and_freeze(config.wp01_dir, config.governance)
    logger.info("STAGE", f"Scientific approval gate passed (version={approval_ver['dataset_version']}).")

    cohort_a_df, _ = load_verified_frozen_cohort(
        config.wp01_dir, "cohort_A", config.governance, gate_result=approval_ver
    )
    sens_dfs = {}
    for sk in ("cohort_B", "cohort_C", "cohort_A_early_event_sensitivity"):
        sdf, _ = load_verified_frozen_cohort(
            config.wp01_dir, sk, config.governance, gate_result=approval_ver
        )
        sens_dfs[sk] = sdf

    phase04_dir = config.output_dir / "phase_04"
    phase04_dir.mkdir(parents=True, exist_ok=True)

    # 2. Patient-level stratified 80/20 splitting & sensitivity inheritance
    primary_split = create_patient_level_splits(cohort_a_df, config, phase04_dir)
    sens_split = inherit_sensitivity_cohort_splits(
        sens_dfs, primary_split["patient_assignments"], config, phase04_dir
    )
    split_manifest_path = write_split_manifest(primary_split, sens_split, config, phase04_dir)
    split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    logger.info("STAGE", "Patient-level splits and sealed holdout written.")

    # 3. Load DEVELOPMENT ONLY for folds, feature types, and validation
    dev_df = load_development_dataset(phase04_dir, "cohort_A")
    sens_dev_dfs = {
        sk: load_development_dataset(phase04_dir, sk)
        for sk in ("cohort_B", "cohort_C", "cohort_A_early_event_sensitivity")
    }

    fold_registry, fold_reg_path = build_fold_registry(dev_df, sens_dev_dfs, config, phase04_dir)
    logger.info("STAGE", "Outer CV, 5x5 repeated CV, and nested inner CV fold registry built.")

    reg_path = config.wp01_dir / "approval" / "clinical_feature_approval_register.csv"
    reg_df = pd.read_csv(reg_path, dtype=str, keep_default_na=False)
    reg_lookup = {r["original_feature_name"]: r for r in reg_df.to_dict(orient="records")}

    feature_type_records, feat_type_path = build_feature_type_register(
        dev_df=dev_df,
        approved_fs_a=approval_ver["approved_fs_a"],
        approved_fs_b=approval_ver["approved_fs_b"],
        approval_register_rows=reg_lookup,
        provisional_tokens=config.provisional_missing_tokens,
        phase04_dir=phase04_dir,
    )

    preproc_spec_path = export_preprocessing_specification(
        feature_type_records, config.validation, config.preprocessing, phase04_dir
    )

    validation_res = validate_preprocessing_pipeline(
        dev_df=dev_df,
        fold_registry=fold_registry,
        approved_fs_a=approval_ver["approved_fs_a"],
        approved_fs_b=approval_ver["approved_fs_b"],
        feature_type_records=feature_type_records,
        split_manifest=split_manifest,
        approval_verification=approval_ver,
        config=config,
        phase04_dir=phase04_dir,
    )
    logger.info("STAGE", "Phase 04 preprocessing & leakage verification passed.")

    after_checksums = snapshot_input_checksums(pre_files)
    immutability = verify_inputs_unmodified(before_checksums, after_checksums)
    if config.governance.require_input_immutability_check and not immutability["inputs_unmodified"]:
        raise RestrictedDataError("Raw input checksums changed during Phase 04 execution.")

    manifest_files = [
        split_manifest_path,
        fold_reg_path,
        feat_type_path,
        preproc_spec_path,
        Path(validation_res["leakage_verification_report_path"]),
        Path(validation_res["preprocessing_validation_report_path"]),
    ]
    p4_manifest = {
        "execution_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "data_mode": config.governance.data_mode,
        "dataset_version": approval_ver["dataset_version"],
        "feature_set_version": approval_ver["feature_set_version"],
        "config_sha256": config.config_sha256,
        "isolation": isolation,
        "immutability_check": immutability,
        "artifact_hashes": {
            p.relative_to(phase04_dir).as_posix(): compute_file_sha256(p)
            for p in manifest_files
        },
    }
    p4_manifest_path = phase04_dir / "phase_04_manifest.json"
    p4_manifest_path.write_text(json.dumps(p4_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "phase04_dir": str(phase04_dir),
        "split_manifest_path": str(split_manifest_path),
        "fold_registry_path": str(fold_reg_path),
        "feature_type_register_path": str(feat_type_path),
        "preprocessing_specification_path": str(preproc_spec_path),
        "leakage_verification_report_path": validation_res["leakage_verification_report_path"],
        "preprocessing_validation_report_path": validation_res["preprocessing_validation_report_path"],
        "phase_04_manifest_path": str(p4_manifest_path),
        "immutability_check": immutability,
        "leakage_passed": validation_res["leakage_report"]["overall_passed"],
    }
