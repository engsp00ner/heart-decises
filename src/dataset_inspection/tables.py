"""Stage J: Reproducible CSV table generation for Phase 02 Tables 1 through 8."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from dataset_inspection.governance import RestrictedSafeLogger

TABLE_FILENAMES = {
    "table_01": "table_01_dataset_file_inventory.csv",
    "table_02": "table_02_dataset_dimensions_and_units.csv",
    "table_03": "table_03_variable_inventory_and_categories.csv",
    "table_04": "table_04_outcome_distributions.csv",
    "table_05": "table_05_missingness_by_variable.csv",
    "table_06": "table_06_identifier_and_duplicate_summaries.csv",
    "table_07": "table_07_data_quality_warnings.csv",
    "table_08": "table_08_preliminary_leakage_candidates.csv",
}


def _write_csv_deterministic(
    rows: list[dict[str, Any]],
    columns: list[str],
    output_path: Path,
) -> Path:
    """Write a deterministic UTF-8 CSV file even when rows are empty."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(columns=columns)
    df.to_csv(output_path, index=False, encoding="utf-8")
    return output_path


def generate_descriptive_tables(
    inspection_payload: dict[str, Any],
    tables_dir: Path,
    logger: RestrictedSafeLogger | None = None,
) -> dict[str, Path]:
    """Generate all 8 required Phase 02 descriptive CSV tables from inspection results."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, Path] = {}

    # Table 1: Dataset file inventory
    t1_rows = list(inspection_payload.get("file_inventory", []))
    t1_cols = [
        "filename",
        "relative_path",
        "extension",
        "size_bytes",
        "sha256",
        "is_supported_format",
        "file_role",
        "load_status",
        "encoding_detected",
        "delimiter_detected",
        "sheet_names",
        "row_count",
        "column_count",
        "duplicate_headers_detected",
        "duplicate_header_names",
        "blank_or_malformed_headers_count",
        "jagged_rows_count",
        "warnings",
        "error_note",
    ]
    generated["table_01"] = _write_csv_deterministic(
        t1_rows, t1_cols, tables_dir / TABLE_FILENAMES["table_01"]
    )

    # Table 2: Dataset dimensions and observational units
    table_summaries = inspection_payload.get("identity_and_integrity", {}).get("table_summaries", {})
    miss_by_table = {
        m["table_name"]: m
        for m in inspection_payload.get("missingness", {}).get("table_summaries", [])
    }
    t2_rows: list[dict[str, Any]] = []
    for tbl_name in sorted(table_summaries):
        s = table_summaries[tbl_name]
        m = miss_by_table.get(tbl_name, {})
        t2_rows.append(
            {
                "table_name": tbl_name,
                "table_role": s.get("table_role", ""),
                "inferred_observational_unit": s.get("observational_unit", ""),
                "row_count": s.get("row_count", 0),
                "column_count": s.get("column_count", 0),
                "overall_missing_pct": m.get("overall_missing_pct", 0.0),
                "completely_missing_columns": m.get("completely_missing_columns", 0),
                "exact_duplicate_rows_all_cols": s.get("exact_duplicate_rows_all_cols", 0),
                "exact_duplicate_rows_excl_index": s.get("exact_duplicate_rows_excl_index", 0),
                "identifier_kinds": ";".join(s.get("identifier_kinds", [])),
            }
        )
    t2_cols = [
        "table_name",
        "table_role",
        "inferred_observational_unit",
        "row_count",
        "column_count",
        "overall_missing_pct",
        "completely_missing_columns",
        "exact_duplicate_rows_all_cols",
        "exact_duplicate_rows_excl_index",
        "identifier_kinds",
    ]
    generated["table_02"] = _write_csv_deterministic(
        t2_rows, t2_cols, tables_dir / TABLE_FILENAMES["table_02"]
    )

    # Table 3: Variable inventory and clinical categories
    t3_rows = list(inspection_payload.get("schema_audit", []))
    t3_cols = [
        "table_name",
        "original_column_name",
        "normalized_name",
        "column_index",
        "dictionary_matched",
        "dictionary_match_type",
        "clinical_category",
        "variable_type",
        "documented_unit",
        "documented_measurement_timing",
        "identifier_status",
        "outcome_status",
        "potential_leakage_status",
        "evidence_source",
        "confidence_level",
        "n_non_missing",
        "n_missing",
        "pct_missing",
        "n_distinct_values",
        "numeric_parse_success_rate",
        "classification_source",
        "step_03_eligibility_status",
        "validation_warnings",
    ]
    generated["table_03"] = _write_csv_deterministic(
        t3_rows, t3_cols, tables_dir / TABLE_FILENAMES["table_03"]
    )

    # Table 4: Outcome distributions
    t4_rows = []
    for rec in inspection_payload.get("outcomes", {}).get("outcome_records", []):
        row = dict(rec)
        cont = row.pop("continuous_summary", None) or {}
        row["timing_median"] = cont.get("median")
        row["timing_min"] = cont.get("min")
        row["timing_max"] = cont.get("max")
        row.pop("category_breakdown", None)
        t4_rows.append(row)
    t4_cols = [
        "table_name",
        "exact_column_name",
        "outcome_domain",
        "outcome_type",
        "is_primary_candidate_endpoint",
        "follow_up_starting_point",
        "observation_window",
        "readmission_specificity",
        "total_records",
        "positive_count",
        "negative_count",
        "alternative_discharge_count",
        "empty_missing_count",
        "provisional_missing_token_count",
        "total_missing_count",
        "unrecognized_code_count",
        "valid_outcome_denominator",
        "positive_prevalence",
        "wilson_ci_95_lower",
        "wilson_ci_95_upper",
        "ci_status",
        "timing_min",
        "timing_median",
        "timing_max",
        "inconsistencies",
    ]
    generated["table_04"] = _write_csv_deterministic(
        t4_rows, t4_cols, tables_dir / TABLE_FILENAMES["table_04"]
    )

    # Table 5: Missingness by variable
    t5_rows = list(inspection_payload.get("missingness", {}).get("variable_missingness", []))
    t5_cols = [
        "table_name",
        "original_column_name",
        "normalized_name",
        "provisional_category",
        "n_total",
        "n_empty_blank",
        "n_provisional_tokens",
        "n_total_missing",
        "pct_missing",
        "missingness_tier",
        "is_completely_missing",
        "has_substantial_missingness",
        "provisional_tokens_detected",
    ]
    generated["table_05"] = _write_csv_deterministic(
        t5_rows, t5_cols, tables_dir / TABLE_FILENAMES["table_05"]
    )

    # Table 6: Identifier and duplicate summaries
    t6_rows = list(
        inspection_payload.get("identity_and_integrity", {}).get("identifier_audit_records", [])
    )
    t6_cols = [
        "table_name",
        "table_role",
        "inferred_observational_unit",
        "identifier_column",
        "identifier_kind",
        "identifier_evidence_source",
        "dictionary_definition",
        "observed_uniqueness_in_table",
        "total_records",
        "distinct_identifiers",
        "missing_identifier_count",
        "duplicate_identifier_keys",
        "duplicate_identifier_excess_rows",
        "records_per_id_min",
        "records_per_id_median",
        "records_per_id_p95",
        "records_per_id_max",
        "records_per_id_mean",
        "repeated_identifiers_gt1_count",
        "exact_duplicate_rows_all_cols",
        "exact_duplicate_rows_excl_index",
        "notes",
    ]
    generated["table_06"] = _write_csv_deterministic(
        t6_rows, t6_cols, tables_dir / TABLE_FILENAMES["table_06"]
    )

    # Table 7: Data quality warnings
    t7_rows = list(inspection_payload.get("quality", {}).get("quality_issues", []))
    t7_cols = [
        "issue_id",
        "table_name",
        "column_name",
        "issue_category",
        "severity",
        "confidence_level",
        "finding_interpretation",
        "affected_count",
        "affected_pct",
        "evidence_summary",
        "clinical_reference_used",
    ]
    generated["table_07"] = _write_csv_deterministic(
        t7_rows, t7_cols, tables_dir / TABLE_FILENAMES["table_07"]
    )

    # Table 8: Preliminary leakage candidates
    t8_rows = list(inspection_payload.get("leakage", {}).get("leakage_records", []))
    t8_cols = [
        "table_name",
        "original_column_name",
        "normalized_name",
        "clinical_category",
        "variable_type",
        "documented_measurement_timing",
        "identifier_status",
        "outcome_status",
        "potential_leakage_status",
        "evidence_source",
        "confidence_level",
        "classification_basis",
        "rationale",
        "step_03_action",
        "scientific_caveat",
    ]
    generated["table_08"] = _write_csv_deterministic(
        t8_rows, t8_cols, tables_dir / TABLE_FILENAMES["table_08"]
    )

    if logger is not None:
        logger.info("STAGE", f"Stage J tables generated: {len(generated)} CSV tables in {tables_dir.name}.")

    return generated
