"""End-to-end deterministic orchestrator for Phase 03 Cohort Definition and Feature Screening."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cohort_definition.cohort_builder import build_candidate_cohorts
from cohort_definition.cohort_rules import apply_cohort_rules
from cohort_definition.competing_outcomes import analyze_competing_outcomes
from cohort_definition.config import Phase03Config, to_inspection_config
from cohort_definition.endpoint_specification import adjudicate_endpoint
from cohort_definition.feature_inventory import build_clinical_feature_inventory
from cohort_definition.feature_sets import build_candidate_feature_sets
from cohort_definition.figures import generate_phase_03_figures
from cohort_definition.governance import (
    RestrictedDataError,
    RestrictedSafeLogger,
    enforce_offline_runtime,
    snapshot_input_checksums,
    validate_execution_isolation,
    verify_inputs_unmodified,
)
from cohort_definition.leakage_firewall import audit_leakage_firewall
from cohort_definition.medication_strategy import evaluate_medication_strategy
from cohort_definition.publication_evidence import (
    PHYSIONET_URL,
    PublicationTimingEvidence,
    lookup_publication_evidence,
)
from cohort_definition.reporting import export_phase_03_artifacts, write_phase_03_manifest
from cohort_definition.tables import generate_phase_03_tables
from cohort_definition.validation import verify_cohort_and_feature_integrity
from dataset_inspection.dictionary_schema import audit_schema_and_dictionary
from dataset_inspection.identity_integrity import audit_identity_and_integrity
from dataset_inspection.inventory import LoadedTable, discover_and_load_dataset
from dataset_inspection.leakage import audit_preliminary_leakage
from dataset_inspection.missingness import analyze_missingness
from dataset_inspection.outcomes import validate_outcomes
from dataset_inspection.quality import audit_data_quality


class _SilentDiagnosticLogger:
    """Suppress internal Phase 02 Stage I console prints during Step 03 traceability capture."""

    def info(self, stage: str, message: str, *, safe_for_console: bool = True) -> None:
        return None


def _select_primary_clinical_table(loaded_tables: list[LoadedTable]) -> LoadedTable:
    """Locate the primary clinical table (preferring dat.csv / main_clinical_table)."""
    candidates = [t for t in loaded_tables if t.role == "main_clinical_table"]
    if not candidates:
        raise FileNotFoundError(
            "No primary clinical table (e.g., dat.csv) found in dataset directory."
        )
    for tbl in candidates:
        if Path(tbl.file_relative_path).name.lower() == "dat.csv":
            return tbl
    return candidates[0]


def _build_publication_evidence_rows(inventory_records: list[Any]) -> list[dict[str, Any]]:
    """Produce publication timing evidence rows for every column of dat.csv."""
    rows: list[dict[str, Any]] = []
    for rec in inventory_records:
        pub = lookup_publication_evidence(rec.original_column_name)
        if pub is not None:
            d = pub.to_dict()
            d["original_variable_name"] = rec.original_column_name
            d["eligibility_decision"] = rec.final_eligibility_recommendation
            rows.append(d)
        else:
            rows.append(
                PublicationTimingEvidence(
                    original_variable_name=rec.original_column_name,
                    clinical_meaning=rec.clinical_meaning,
                    evidence_source=rec.evidence_source,
                    doi_or_url=PHYSIONET_URL,
                    publication_section="Not matched in Zhang et al. (2021) variable registry",
                    supporting_timing_statement=rec.publication_timing_statement,
                    documented_measurement_window=rec.publication_timing_window,
                    earliest_justified_availability=rec.earliest_supported_availability,
                    evidence_confidence=rec.evidence_confidence,
                    eligibility_decision=rec.final_eligibility_recommendation,
                    scientific_rationale=rec.inclusion_or_exclusion_rationale,
                ).to_dict()
            )
    return rows


def run_phase_03_pipeline(config: Phase03Config) -> dict[str, Any]:
    """Execute Step 03 Cohort Definition and Clinical Feature Screening deterministically."""
    enforce_offline_runtime()

    project_root = (
        config.config_path.resolve().parent.parent
        if config.config_path is not None and config.config_path.parent.name == "configs"
        else Path.cwd().resolve()
    )

    isolation = validate_execution_isolation(
        config.data_dir,
        config.output_dir,
        project_root,
        config.governance,
    )

    if not config.data_dir.exists() or not config.data_dir.is_dir():
        raise FileNotFoundError(f"Configured data_dir does not exist: {config.data_dir}")

    log_path = (
        config.output_dir / "reports" / "pipeline_execution.log"
        if config.governance.data_mode == "restricted_local"
        else None
    )
    logger = RestrictedSafeLogger(
        data_mode=config.governance.data_mode,
        quiet_console=config.governance.quiet_console,
        log_file=log_path,
    )
    logger.info("GOVERNANCE", f"Execution isolation verified={isolation['isolation_verified']}.")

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

    p2_config = to_inspection_config(config)
    inv_result = discover_and_load_dataset(config.data_dir, p2_config, logger)
    loaded_tables: list[LoadedTable] = inv_result["loaded_tables"]
    primary_table = _select_primary_clinical_table(loaded_tables)

    schema_result = audit_schema_and_dictionary(loaded_tables, p2_config, logger)
    schema_records = schema_result["schema_records"]
    dictionary_index = schema_result["dictionary_index"]

    identity_result = audit_identity_and_integrity(loaded_tables, schema_records, p2_config, logger)
    outcome_result = validate_outcomes(
        loaded_tables, schema_records, dictionary_index, identity_result, p2_config, logger
    )
    missingness_result = analyze_missingness(loaded_tables, schema_records, p2_config, logger)
    quality_result = audit_data_quality(loaded_tables, schema_records, p2_config, logger)

    # Run Phase 02 preliminary discharge diagnostic silently for traceability only (does NOT govern Step 03!)
    audit_preliminary_leakage(schema_records, dictionary_index, _SilentDiagnosticLogger())
    logger.info(
        "DIAGNOSTIC",
        "Phase 02 preliminary discharge-time audit captured for traceability only (does not govern Step 03 eligibility).",
    )

    # Stages C & D first so Cohort A indices are available for early-event & competing audits
    exclusion_result = apply_cohort_rules(primary_table, config)

    # Stage B: Revised Admission-Day Baseline Assessment Prediction & early-event window audit
    endpoint_result = adjudicate_endpoint(
        primary_table,
        schema_records,
        dictionary_index,
        outcome_result,
        config,
        cohort_a_indices=exclusion_result["cohort_indices"]["cohort_A"],
    )

    # Stages F & G: Variable-level publication timing evidence & 10-status clinical screening
    inventory_records = build_clinical_feature_inventory(
        primary_table, schema_records, dictionary_index, quality_result, missingness_result, config
    )
    inventory_lookup = {r.original_column_name: r for r in inventory_records}
    publication_evidence_rows = _build_publication_evidence_rows(inventory_records)

    # Stage H: Strict leakage firewall evaluated under Admission-Day Baseline Assessment Prediction
    leakage_firewall = audit_leakage_firewall(inventory_records, primary_table, config)
    logger.info(
        "STAGE",
        f"Stage H completed: final Step 03 feature screening & leakage firewall evaluated relative to {config.endpoint.proposed_prediction_time}.",
    )

    # Stage I: Medication strategy audit (dat_md.csv -> FS-M separately deferred)
    medication_strategy = evaluate_medication_strategy(
        loaded_tables, primary_table, schema_records, dictionary_index, identity_result, config
    )

    # Stages J & K: Revised candidate feature sets (FS-A, FS-B, FS-C, FS-M) with pending approval gates
    feature_sets = build_candidate_feature_sets(
        inventory_records, medication_strategy, missingness_result, quality_result
    )

    # Stage E: Competing mortality & 7-criterion survival feasibility audit
    competing_outcomes = analyze_competing_outcomes(
        primary_table, exclusion_result, outcome_result, endpoint_result, config
    )

    # Stage L: Candidate cohort construction & integrity verification
    cohort_build_result = build_candidate_cohorts(
        primary_table,
        exclusion_result,
        feature_sets["FS_A"]["allowlist_columns"],
        feature_sets["FS_B"]["allowlist_columns"],
        inventory_lookup,
        config,
    )

    integrity_verification = verify_cohort_and_feature_integrity(
        primary_table=primary_table,
        exclusion_result=exclusion_result,
        cohort_build_result=cohort_build_result,
        feature_sets=feature_sets,
        inventory_records=inventory_records,
        config=config,
    )

    miss_by_table = {m["table_name"]: m for m in missingness_result.get("table_summaries", [])}
    id_by_table = {}
    for id_rec in identity_result.get("identifier_audit_records", []):
        if id_rec.table_name not in id_by_table:
            id_by_table[id_rec.table_name] = id_rec

    source_table_rows = []
    for tbl in loaded_tables:
        if tbl.role == "data_dictionary":
            continue
        id_rec = id_by_table.get(tbl.table_name)
        m_rec = miss_by_table.get(tbl.table_name, {})
        source_table_rows.append(
            {
                "table_name": tbl.table_name,
                "table_role": tbl.role,
                "row_count": tbl.row_count,
                "column_count": tbl.column_count,
                "distinct_patient_ids": id_rec.distinct_identifiers if id_rec else 0,
                "missing_patient_ids": id_rec.missing_identifier_count if id_rec else 0,
                "duplicate_patient_id_keys": id_rec.duplicate_identifier_keys if id_rec else 0,
                "observational_unit": id_rec.inferred_observational_unit if id_rec else "unresolved",
                "overall_missing_pct": m_rec.get("overall_missing_pct", 0.0),
            }
        )

    payload: dict[str, Any] = {
        "project_title": config.project_title,
        "phase": config.phase,
        "governance": {
            "data_mode": config.governance.data_mode,
            "workspace_isolation": isolation,
            "offline_only": True,
            "raw_data_modified": False,
        },
        "source_population_summary": {
            "primary_table_name": primary_table.table_name,
            "table_rows": source_table_rows,
        },
        "endpoint_specification": endpoint_result["specification"].to_dict(),
        "endpoint_concepts": endpoint_result["concept_matrix"],
        "endpoint_hypotheses": endpoint_result["hypothesis_comparison"],
        "early_event_window_audit": endpoint_result["early_event_window_audit"],
        "exclusion_log": [r.to_dict() for r in exclusion_result["exclusion_log"]],
        "disposition_reconciliation": exclusion_result["disposition_reconciliation"],
        "cohort_comparison": cohort_build_result["cohort_comparison"],
        "recommended_primary_cohort": cohort_build_result["recommended_primary_cohort"],
        "freeze_status": cohort_build_result["freeze_status"],
        "competing_outcomes": competing_outcomes,
        "inventory_dicts": [r.to_dict() for r in inventory_records],
        "publication_timing_evidence": publication_evidence_rows,
        "leakage_firewall": leakage_firewall,
        "medication_strategy": medication_strategy,
        "feature_sets": feature_sets,
        "integrity_verification": integrity_verification,
    }

    written_artifacts = export_phase_03_artifacts(
        payload=payload,
        cohort_dfs=cohort_build_result["cohort_dataframes"],
        output_dir=config.output_dir,
        logger=logger,
    )
    written_tables = generate_phase_03_tables(
        payload=payload,
        tables_dir=config.output_dir / "tables",
        logger=logger,
    )
    written_figures: list[Path] = []
    if config.figures.generate_figures:
        written_figures = generate_phase_03_figures(
            payload=payload,
            figures_dir=config.output_dir / "figures",
            dpi=config.figures.dpi,
            formats=config.figures.formats,
            logger=logger,
        )

    after_checksums = snapshot_input_checksums(pre_files)
    immutability = verify_inputs_unmodified(before_checksums, after_checksums)
    if config.governance.require_input_immutability_check and not immutability["inputs_unmodified"]:
        raise RestrictedDataError(
            "Input immutability verification failed: source checksums changed during Phase 03 execution."
        )

    all_generated = (
        list(written_artifacts.values()) + list(written_tables.values()) + written_figures
    )
    manifest_path = write_phase_03_manifest(
        reports_dir=config.output_dir / "reports",
        execution_timestamp_utc=datetime.now(timezone.utc).isoformat(),
        data_mode=config.governance.data_mode,
        config_path=config.config_path,
        config_sha256=config.config_sha256,
        input_immutability=immutability,
        workspace_isolation=isolation,
        integrity_verification=integrity_verification,
        generated_files=all_generated,
        output_root=config.output_dir,
        logger=logger,
    )

    logger.info("PIPELINE", "Phase 03 cohort definition & feature screening pipeline completed.")
    return {
        "payload": payload,
        "written_artifacts": written_artifacts,
        "written_tables": written_tables,
        "written_figures": written_figures,
        "execution_manifest": manifest_path,
        "immutability_check": immutability,
        "integrity_verification": integrity_verification,
    }
