"""Stage F & G: Complete clinical feature inventory (21 required fields) and 10-status eligibility screening."""

from __future__ import annotations

from typing import Any

from cohort_definition.clinical_taxonomy import (
    classify_clinical_taxonomy,
    get_redundancy_group,
)
from cohort_definition.config import Phase03Config
from cohort_definition.feature_eligibility import (
    ClinicalFeatureInventoryRecord,
    evaluate_feature_eligibility,
)
from dataset_inspection.dictionary_schema import DictionaryEntry, VariableSchemaRecord
from dataset_inspection.inventory import LoadedTable


def _extract_quality_context(
    quality_result: dict[str, Any],
    table_name: str,
    schema_records: list[VariableSchemaRecord],
) -> tuple[dict[str, list[str]], set[str], set[str]]:
    """Summarize data quality findings, duplicate columns, and constant columns per column."""
    issues_by_col: dict[str, list[str]] = {}
    duplicate_copy_cols: set[str] = set()
    constant_cols: set[str] = set()
    distinct_by_col = {r.original_column_name: r.n_distinct_values for r in schema_records}

    for issue in quality_result.get("quality_issues", []):
        if issue.table_name != table_name:
            continue
        col_field = issue.column_name
        cat = issue.issue_category
        if cat == "SUSPICIOUS_DUPLICATE_COLUMN":
            parts = [c.strip() for c in col_field.split(",") if c.strip()]
            for p in parts:
                issues_by_col.setdefault(p, []).append(f"{cat}:{issue.severity}")
            # Avoid treating two distinct constant comorbidities (e.g., both 0 or both 1) as copies.
            non_constant_group = any(distinct_by_col.get(p, 0) > 1 for p in parts)
            if non_constant_group:
                for p in parts[1:]:
                    duplicate_copy_cols.add(p)
            for p in parts:
                if "duplicate" in p.lower() or "copy" in p.lower() or "__dup" in p.lower():
                    duplicate_copy_cols.add(p)
        else:
            issues_by_col.setdefault(col_field, []).append(f"{cat}:{issue.severity}")
            if cat == "CONSTANT_COLUMN":
                constant_cols.add(col_field)

    return issues_by_col, duplicate_copy_cols, constant_cols


def build_clinical_feature_inventory(
    primary_table: LoadedTable,
    schema_records: list[VariableSchemaRecord],
    dictionary_index: dict[str, Any],
    quality_result: dict[str, Any],
    missingness_result: dict[str, Any],
    config: Phase03Config,
) -> list[ClinicalFeatureInventoryRecord]:
    """Audit every single column of the primary clinical table with all 21 Stage F fields."""
    table_schema = [r for r in schema_records if r.table_name == primary_table.table_name]
    miss_by_col = {
        m.original_column_name: m
        for m in missingness_result.get("variable_missingness", [])
        if m.table_name == primary_table.table_name
    }
    issues_by_col, duplicate_copy_cols, constant_cols = _extract_quality_context(
        quality_result, primary_table.table_name, table_schema
    )

    records: list[ClinicalFeatureInventoryRecord] = []
    for s_rec in table_schema:
        dict_entry: DictionaryEntry | None = (
            dictionary_index["by_exact"].get(s_rec.original_column_name)
            or dictionary_index["by_exact"].get(s_rec.original_column_name.lower())
            or dictionary_index["by_normalized"].get(s_rec.normalized_name)
        )
        miss_rec = miss_by_col.get(s_rec.original_column_name)
        pct_missing = float(miss_rec.pct_missing) if miss_rec is not None else s_rec.pct_missing
        is_completely_missing = (
            bool(miss_rec.is_completely_missing)
            if miss_rec is not None
            else (s_rec.n_non_missing == 0)
        )
        is_blank_index = s_rec.original_column_name.strip() == "" or s_rec.original_column_name.strip().lower().startswith(
            "unnamed:"
        )
        is_dup_copy = s_rec.original_column_name in duplicate_copy_cols
        is_constant = s_rec.original_column_name in constant_cols
        quality_flags = issues_by_col.get(s_rec.original_column_name, [])

        taxonomy_rule = classify_clinical_taxonomy(
            norm_name=s_rec.normalized_name,
            orig_name=s_rec.original_column_name,
            dict_entry=dict_entry,
            id_status=s_rec.potential_identifier_status,
            outcome_status=s_rec.outcome_status,
            table_role=primary_table.role,
        )
        redundancy_group, redundancy_note = get_redundancy_group(s_rec.normalized_name)

        record = evaluate_feature_eligibility(
            schema_rec=s_rec,
            dict_entry=dict_entry,
            taxonomy_rule=taxonomy_rule,
            pct_missing=pct_missing,
            is_completely_missing=is_completely_missing,
            is_blank_index=is_blank_index,
            is_duplicate_copy=is_dup_copy,
            is_constant=is_constant,
            quality_flags=quality_flags,
            redundancy_group=redundancy_group,
            redundancy_note=redundancy_note,
            config=config,
        )
        records.append(record)

    return records
