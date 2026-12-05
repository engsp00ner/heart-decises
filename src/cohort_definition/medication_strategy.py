"""Stage I: Medication table inspection (dat_md.csv), 1:N cardinality audit, and timing policy."""

from __future__ import annotations

from collections import Counter
from typing import Any

from cohort_definition.config import Phase03Config
from dataset_inspection.dictionary_schema import VariableSchemaRecord
from dataset_inspection.inventory import LoadedTable


def evaluate_medication_strategy(
    loaded_tables: list[LoadedTable],
    primary_table: LoadedTable,
    schema_records: list[VariableSchemaRecord],
    dictionary_index: dict[str, Any],
    identity_result: dict[str, Any],
    config: Phase03Config,
) -> dict[str, Any]:
    """Audit medication tables for 1:N cardinality, pre-prediction timing, and join safety."""
    med_tables = [t for t in loaded_tables if t.role == "medication_table"]
    if not med_tables:
        return {
            "medication_table_present": False,
            "table_summaries": [],
            "pre_prediction_timing_verified": False,
            "eligible_for_primary_admission_model": False,
            "fs_c_status": "UNAVAILABLE_NO_MEDICATION_TABLE",
            "primary_recommendation": "Clinical-table-only (dat.csv) primary specification; no medication table present.",
            "join_safety_policy": "Direct 1:N joins prohibited.",
        }

    provisional_tokens = set(config.provisional_missing_tokens)
    pid_col = config.endpoint.patient_id_column
    rel_checks = identity_result.get("relational_integrity_checks", [])

    table_summaries: list[dict[str, Any]] = []
    any_timing_verified = False

    for med_tbl in med_tables:
        col_map = {m.original_name: m.internal_name for m in med_tbl.column_mappings}
        med_cols = [m.original_name for m in med_tbl.column_mappings]
        med_schema = [r for r in schema_records if r.table_name == med_tbl.table_name]

        # Inspect join key cardinality
        pid_internal = col_map.get(pid_col)
        distinct_keys = 0
        max_rows_per_key = 0
        median_rows_per_key = 0.0
        if pid_internal is not None:
            raw_keys = [
                ("" if v is None else str(v)).strip()
                for v in med_tbl.df[pid_internal].tolist()
            ]
            valid_keys = [k for k in raw_keys if k != "" and k.lower() not in provisional_tokens]
            counts = Counter(valid_keys)
            distinct_keys = len(counts)
            if counts:
                mults = sorted(counts.values())
                max_rows_per_key = mults[-1]
                mid = len(mults) // 2
                median_rows_per_key = float(
                    mults[mid] if len(mults) % 2 == 1 else (mults[mid - 1] + mults[mid]) / 2.0
                )

        rel_match = next(
            (
                c
                for c in rel_checks
                if {c["left_table"], c["right_table"]} == {primary_table.table_name, med_tbl.table_name}
            ),
            None,
        )

        # Check whether explicit pre-prediction / admission-time medication timestamps exist
        timing_cols = [
            c
            for c in med_cols
            if any(tok in c.lower() for tok in ("time", "date", "timing", "order", "pre_admission", "prior"))
        ]
        dict_confirms_pre_admission = False
        for rec in med_schema:
            entry = (
                dictionary_index["by_exact"].get(rec.original_column_name)
                or dictionary_index["by_normalized"].get(rec.normalized_name)
            )
            if entry is not None:
                doc_str = f"{entry.timing} {entry.definition}".lower()
                if any(p in doc_str for p in ("before admission", "pre-admission", "prior to admission", "at admission")):
                    dict_confirms_pre_admission = True

        # Even if timing columns exist, unless verified pre-T_0, mark unverified
        timing_verified = bool(dict_confirms_pre_admission)
        if timing_verified:
            any_timing_verified = True

        table_summaries.append(
            {
                "table_name": med_tbl.table_name,
                "row_count": med_tbl.row_count,
                "column_count": med_tbl.column_count,
                "columns": med_cols,
                "distinct_join_keys": distinct_keys,
                "max_rows_per_patient": max_rows_per_key,
                "median_rows_per_patient": median_rows_per_key,
                "observed_cardinality": (
                    rel_match["observed_cardinality"]
                    if rel_match
                    else ("1:N" if max_rows_per_key > 1 else "1:1")
                ),
                "matched_primary_keys": rel_match["matched_keys"] if rel_match else None,
                "unmatched_medication_only_keys": (
                    rel_match["right_only_unmatched_keys"]
                    if rel_match and rel_match["right_table"] == med_tbl.table_name
                    else (rel_match["left_only_unmatched_keys"] if rel_match else None)
                ),
                "timing_columns_detected": timing_cols,
                "dictionary_confirms_pre_admission_timing": dict_confirms_pre_admission,
                "pre_prediction_timing_verified": timing_verified,
                "clinical_interpretation": (
                    "Zigong dat_md.csv represents inpatient medication administration/order records in a 1:N "
                    "relationship with dat.csv without confirmed pre-admission vs post-T_0 order timestamps. "
                    "Including inpatient prescriptions introduces post-admission treatment leakage into an admission-time model."
                ),
            }
        )

    return {
        "medication_table_present": True,
        "table_summaries": table_summaries,
        "pre_prediction_timing_verified": any_timing_verified,
        "eligible_for_primary_admission_model": False,
        "fs_c_status": (
            "CONDITIONALLY_AVAILABLE_REQUIRES_RESEARCHER_APPROVAL"
            if any_timing_verified
            else "UNAVAILABLE_PENDING_MEDICATION_TIMING_VERIFICATION"
        ),
        "primary_recommendation": (
            "Use clinical-table-only (dat.csv) feature sets (FS-A primary, FS-B landmark sensitivity). "
            "Exclude dat_md.csv medication predictors from admission-time modeling unless pre-prediction "
            "timing is independently documented and approved."
        ),
        "join_safety_policy": (
            "1) NEVER perform a direct one-to-many join of dat_md.csv onto dat.csv (duplicates patients). "
            "2) If FS-C is later authorized, aggregate strictly to patient-level pre-prediction indicators "
            "before merging and fit any vocabulary/frequency encoding exclusively inside Step 04 training folds."
        ),
    }
