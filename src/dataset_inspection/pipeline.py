"""End-to-end deterministic orchestrator for Phase 02 Dataset Inspection and Validation."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dataset_inspection.config import InspectionConfig
from dataset_inspection.dictionary_schema import audit_schema_and_dictionary
from dataset_inspection.figures import generate_descriptive_figures
from dataset_inspection.governance import (
    RestrictedDataError,
    RestrictedSafeLogger,
    check_workspace_isolation,
    enforce_offline_runtime,
    snapshot_input_checksums,
    verify_inputs_unmodified,
)
from dataset_inspection.identity_integrity import audit_identity_and_integrity
from dataset_inspection.inventory import discover_and_load_dataset
from dataset_inspection.leakage import audit_preliminary_leakage
from dataset_inspection.missingness import analyze_missingness
from dataset_inspection.outcomes import validate_outcomes
from dataset_inspection.quality import audit_data_quality
from dataset_inspection.reporting import generate_local_reports, write_execution_manifest
from dataset_inspection.tables import generate_descriptive_tables


def run_phase_02_pipeline(config: InspectionConfig) -> dict[str, Any]:
    """Execute Stages C through J deterministically while preserving raw inputs."""
    enforce_offline_runtime()

    project_root = (
        config.config_path.resolve().parent.parent
        if config.config_path is not None and config.config_path.parent.name == "configs"
        else Path.cwd().resolve()
    )
    log_path = (
        config.reports_dir / "pipeline_execution.log"
        if config.governance.data_mode == "restricted_local"
        else None
    )
    logger = RestrictedSafeLogger(
        data_mode=config.governance.data_mode,
        quiet_console=config.governance.quiet_console,
        log_file=log_path,
    )

    isolation = check_workspace_isolation(
        config.data_dir,
        project_root,
        config.governance.data_mode,
    )
    if isolation["warning_message"] and config.governance.warn_if_inside_workspace:
        logger.info("GOVERNANCE", isolation["warning_message"], safe_for_console=True)

    # Pre-execution snapshot of all input file SHA-256 digests before opening any data file.
    if not config.data_dir.exists() or not config.data_dir.is_dir():
        raise FileNotFoundError(f"Configured data_dir does not exist: {config.data_dir}")

    pre_files = sorted(
        (
            p
            for p in (
                config.data_dir.rglob("*")
                if config.recursive_discovery
                else config.data_dir.glob("*")
            )
            if p.is_file()
        ),
        key=lambda p: p.relative_to(config.data_dir).as_posix(),
    )
    before_checksums = snapshot_input_checksums(pre_files)

    # Stage C: Inventory and structural loading
    inv_result = discover_and_load_dataset(config.data_dir, config, logger)
    loaded_tables = inv_result["loaded_tables"]

    # Stage D: Schema and clinical dictionary audit
    schema_result = audit_schema_and_dictionary(loaded_tables, config, logger)
    schema_records = schema_result["schema_records"]
    dictionary_index = schema_result["dictionary_index"]

    # Stage E: Patient identity and relational integrity
    identity_result = audit_identity_and_integrity(
        loaded_tables, schema_records, config, logger
    )

    # Stage F: Outcome validation
    outcome_result = validate_outcomes(
        loaded_tables, schema_records, dictionary_index, identity_result, config, logger
    )

    # Stage G: Descriptive missingness analysis
    missingness_result = analyze_missingness(loaded_tables, schema_records, config, logger)

    # Stage H: Data quality and unit-verified plausibility audit
    quality_result = audit_data_quality(loaded_tables, schema_records, config, logger)

    # Stage I: Preliminary discharge-time leakage audit (also populates potential_leakage_status on schema_records)
    leakage_result = audit_preliminary_leakage(schema_records, dictionary_index, logger)

    # Assemble deterministic JSON payload (no volatile timestamps inside dataset_inspection.json).
    inspection_payload: dict[str, Any] = {
        "project_title": config.project_title,
        "phase": config.phase,
        "governance": {
            "data_mode": config.governance.data_mode,
            "workspace_isolation": isolation,
            "offline_only": True,
            "raw_data_modified": False,
        },
        "dimension_comparison": inv_result["dimension_comparison"],
        "file_inventory": [r.to_dict() for r in inv_result["inventory_records"]],
        "dictionary_summary": {
            "dictionary_tables_count": dictionary_index["dictionary_tables_count"],
            "dictionary_entries_count": dictionary_index["dictionary_entries_count"],
        },
        "dictionary_only_variables": schema_result["dictionary_only_variables"],
        "category_summary": schema_result["category_summary"],
        "provenance_summary": schema_result["provenance_summary"],
        "schema_audit": [r.to_dict() for r in schema_records],
        "identity_and_integrity": {
            "identifier_audit_records": [
                r.to_dict() for r in identity_result["identifier_audit_records"]
            ],
            "table_summaries": identity_result["table_summaries"],
            "relational_integrity_checks": identity_result["relational_integrity_checks"],
            "patient_identity_assessment": identity_result["patient_identity_assessment"],
        },
        "outcomes": {
            "outcome_records": [r.to_dict() for r in outcome_result["outcome_records"]],
            "temporal_origin_diagnostics": outcome_result["temporal_origin_diagnostics"],
            "cross_horizon_checks": outcome_result["cross_horizon_checks"],
            "multicategorical_dispositions": outcome_result["multicategorical_dispositions"],
            "mortality_readmission_overlap": outcome_result["mortality_readmission_overlap"],
            "primary_endpoint_note": outcome_result["primary_endpoint_note"],
        },
        "missingness": {
            "variable_missingness": [
                r.to_dict() for r in missingness_result["variable_missingness"]
            ],
            "table_summaries": missingness_result["table_summaries"],
            "tier_counts": missingness_result["tier_counts"],
            "variable_missingness_quantiles": missingness_result[
                "variable_missingness_quantiles"
            ],
            "completely_missing_variables": missingness_result["completely_missing_variables"],
            "co_missing_clusters": missingness_result["co_missing_clusters"],
            "co_missing_high_jaccard_pairs": missingness_result[
                "co_missing_high_jaccard_pairs"
            ],
            "missingness_mechanism_note": missingness_result["missingness_mechanism_note"],
        },
        "quality": {
            "quality_issues": [i.to_dict() for i in quality_result["quality_issues"]],
            "summary_by_category": quality_result["summary_by_category"],
            "summary_by_severity": quality_result["summary_by_severity"],
        },
        "leakage": {
            "leakage_records": [r.to_dict() for r in leakage_result["leakage_records"]],
            "summary_by_classification": leakage_result["summary_by_classification"],
            "reference_prediction_time": leakage_result["reference_prediction_time"],
            "caveat": leakage_result["caveat"],
        },
    }

    # Stage J: Reports, Tables 1-8, and Figures
    written_reports = generate_local_reports(inspection_payload, config.reports_dir, logger)
    written_tables = generate_descriptive_tables(
        inspection_payload, config.results_dir / "tables", logger
    )
    written_figures: list[Path] = []
    if config.figures.generate_figures:
        written_figures = generate_descriptive_figures(
            inspection_payload,
            config.results_dir / "figures",
            dpi=config.figures.dpi,
            formats=config.figures.formats,
            logger=logger,
        )

    # Post-execution input immutability verification
    after_checksums = snapshot_input_checksums(pre_files)
    immutability = verify_inputs_unmodified(before_checksums, after_checksums)
    if config.governance.require_input_immutability_check and not immutability["inputs_unmodified"]:
        raise RestrictedDataError(
            "Input immutability verification failed: input checksums changed during execution."
        )

    all_generated = list(written_reports.values()) + list(written_tables.values()) + written_figures
    manifest_path = write_execution_manifest(
        reports_dir=config.reports_dir,
        execution_timestamp_utc=datetime.now(timezone.utc).isoformat(),
        data_mode=config.governance.data_mode,
        config_path=config.config_path,
        config_sha256=config.config_sha256,
        input_immutability=immutability,
        workspace_isolation=isolation,
        generated_files=all_generated,
        logger=logger,
    )

    logger.info("PIPELINE", "Phase 02 inspection pipeline completed successfully.")
    return {
        "inspection_payload": inspection_payload,
        "written_reports": written_reports,
        "written_tables": written_tables,
        "written_figures": written_figures,
        "execution_manifest": manifest_path,
        "immutability_check": immutability,
    }
