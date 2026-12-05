"""Stage E: Patient identity, observational unit, duplicates, and relational integrity audit."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from dataset_inspection.config import InspectionConfig
from dataset_inspection.dictionary_schema import VariableSchemaRecord
from dataset_inspection.governance import RestrictedSafeLogger
from dataset_inspection.inventory import LoadedTable

PATIENT_ID_KINDS = {"patient_id_dictionary_verified", "patient_id_candidate"}
EPISODE_ID_KINDS = {"episode_id_dictionary_verified", "episode_or_admission_id_candidate"}


@dataclass
class IdentifierAuditRecord:
    """Identifier multiplicity and duplicate audit for one table/identifier pair."""

    table_name: str
    table_role: str
    inferred_observational_unit: str
    identifier_column: str
    identifier_kind: str
    identifier_evidence_source: str
    dictionary_definition: str
    observed_uniqueness_in_table: bool
    total_records: int
    distinct_identifiers: int
    missing_identifier_count: int
    duplicate_identifier_keys: int
    duplicate_identifier_excess_rows: int
    records_per_id_min: int | None
    records_per_id_median: float | None
    records_per_id_p95: float | None
    records_per_id_max: int | None
    records_per_id_mean: float | None
    repeated_identifiers_gt1_count: int
    exact_duplicate_rows_all_cols: int
    exact_duplicate_rows_excl_index: int
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize identifier audit row."""
        return {
            "table_name": self.table_name,
            "table_role": self.table_role,
            "inferred_observational_unit": self.inferred_observational_unit,
            "identifier_column": self.identifier_column,
            "identifier_kind": self.identifier_kind,
            "identifier_evidence_source": self.identifier_evidence_source,
            "dictionary_definition": self.dictionary_definition,
            "observed_uniqueness_in_table": self.observed_uniqueness_in_table,
            "total_records": self.total_records,
            "distinct_identifiers": self.distinct_identifiers,
            "missing_identifier_count": self.missing_identifier_count,
            "duplicate_identifier_keys": self.duplicate_identifier_keys,
            "duplicate_identifier_excess_rows": self.duplicate_identifier_excess_rows,
            "records_per_id_min": self.records_per_id_min,
            "records_per_id_median": round(self.records_per_id_median, 4)
            if self.records_per_id_median is not None
            else None,
            "records_per_id_p95": round(self.records_per_id_p95, 4)
            if self.records_per_id_p95 is not None
            else None,
            "records_per_id_max": self.records_per_id_max,
            "records_per_id_mean": round(self.records_per_id_mean, 4)
            if self.records_per_id_mean is not None
            else None,
            "repeated_identifiers_gt1_count": self.repeated_identifiers_gt1_count,
            "exact_duplicate_rows_all_cols": self.exact_duplicate_rows_all_cols,
            "exact_duplicate_rows_excl_index": self.exact_duplicate_rows_excl_index,
            "notes": "; ".join(self.notes),
        }


def _classify_identifier_kind(schema_rec: VariableSchemaRecord) -> tuple[str | None, str]:
    """Determine identifier role and provenance, prioritizing verified dictionary semantics."""
    status = schema_rec.potential_identifier_status
    if status == "row_index_candidate":
        return "row_index", "column_name_heuristic"
    if status == "dictionary_verified_patient_identifier":
        return "patient_id_dictionary_verified", "dictionary_confirmed"
    if status == "patient_identifier_candidate":
        return "patient_id_candidate", "column_name_heuristic"
    if status == "dictionary_verified_episode_identifier":
        return "episode_id_dictionary_verified", "dictionary_confirmed"
    if status in {"hospitalization_identifier_candidate", "heuristic_episode_or_patient_identifier_unverified"}:
        return "episode_or_admission_id_candidate", "column_name_heuristic"

    if schema_rec.provisional_category == "Identifiers":
        norm = schema_rec.normalized_name
        if schema_rec.dictionary_matched and "patient" in schema_rec.dictionary_definition.lower():
            return "patient_id_dictionary_verified", "dictionary_confirmed"
        if any(k in norm for k in ("patient", "subject", "mrn")):
            return "patient_id_candidate", "column_name_heuristic"
        return "episode_or_admission_id_candidate", "column_name_heuristic"

    return None, "none"


def _exact_duplicate_counts(table: LoadedTable, index_internal_cols: set[str]) -> tuple[int, int]:
    """Count exact duplicate rows including and excluding auto-index columns."""
    if table.row_count <= 1:
        return 0, 0
    all_dups = int(table.df.duplicated(keep="first").sum())
    non_idx_cols = [c for c in table.df.columns if c not in index_internal_cols]
    if non_idx_cols:
        excl_dups = int(table.df[non_idx_cols].duplicated(keep="first").sum())
    else:
        excl_dups = all_dups
    return all_dups, excl_dups


def _infer_observational_unit(
    table: LoadedTable,
    id_kinds_present: list[str],
    records_per_id_max: int | None,
) -> str:
    """Infer provisional observational unit from verified dictionary semantics and multiplicity."""
    if table.role == "medication_table":
        return "medication_record_candidate"
    if "follow" in table.table_name.lower():
        return "follow_up_record_candidate"

    has_patient_id = any(k in PATIENT_ID_KINDS for k in id_kinds_present)
    has_episode_id = any(k in EPISODE_ID_KINDS for k in id_kinds_present)

    if has_patient_id and not has_episode_id:
        if records_per_id_max is not None and records_per_id_max > 1:
            return "repeated_records_per_patient_id"
        return "unique_patient_id_record_candidate"
    if has_patient_id and has_episode_id:
        return "hospitalization_episode_with_patient_id"
    if has_episode_id:
        if records_per_id_max is not None and records_per_id_max > 1:
            return "sub_episode_or_duplicated_identifier"
        return "episode_or_unverified_patient_candidate"
    return "unresolved"


def _compute_cardinality(left_counts: Counter[str], right_counts: Counter[str]) -> str:
    """Classify join cardinality between two identifier count maps."""
    shared = set(left_counts) & set(right_counts)
    if not shared:
        return "0:0_NO_OVERLAP"
    left_max = max(left_counts[k] for k in shared)
    right_max = max(right_counts[k] for k in shared)
    if left_max == 1 and right_max == 1:
        return "1:1"
    if left_max == 1 and right_max > 1:
        return "1:N"
    if left_max > 1 and right_max == 1:
        return "N:1"
    return "N:M"


def audit_identity_and_integrity(
    loaded_tables: list[LoadedTable],
    schema_records: list[VariableSchemaRecord],
    config: InspectionConfig,
    logger: RestrictedSafeLogger,
) -> dict[str, Any]:
    """Audit patient/episode identifiers, observed uniqueness, duplicates, and cross-table integrity."""
    provisional_tokens = set(config.missingness.provisional_tokens)
    data_tables = [t for t in loaded_tables if t.role != "data_dictionary"]
    schema_by_table: dict[str, list[VariableSchemaRecord]] = {}
    for rec in schema_records:
        schema_by_table.setdefault(rec.table_name, []).append(rec)

    audit_records: list[IdentifierAuditRecord] = []
    table_key_maps: dict[tuple[str, str], Counter[str]] = {}
    table_summaries: dict[str, dict[str, Any]] = {}

    has_verified_patient_id = False
    has_dict_verified_patient_id = False
    has_repeated_per_patient = False
    observed_primary_table_id_unique = False

    for table in data_tables:
        recs = schema_by_table.get(table.table_name, [])
        id_candidates: list[tuple[VariableSchemaRecord, str, str]] = []
        row_index_internals: set[str] = set()

        for r in recs:
            kind, ev_source = _classify_identifier_kind(r)
            if kind == "row_index":
                row_index_internals.add(r.internal_column_name)
            elif kind is not None:
                id_candidates.append((r, kind, ev_source))

        all_dups, excl_dups = _exact_duplicate_counts(table, row_index_internals)
        kinds_present = [k for _, k, _ in id_candidates]

        for r, kind, ev_source in id_candidates:
            vals = [("" if v is None else str(v)).strip() for v in table.df[r.internal_column_name].tolist()]
            valid_vals = [v for v in vals if v != "" and v.lower() not in provisional_tokens]
            missing_id_count = len(vals) - len(valid_vals)
            counts = Counter(valid_vals)
            table_key_maps[(table.table_name, r.normalized_name)] = counts

            distinct_ids = len(counts)
            mults = list(counts.values())
            dup_keys = sum(1 for c in mults if c > 1)
            dup_excess = sum(c - 1 for c in mults if c > 1)
            max_m = max(mults) if mults else None
            is_unique_in_table = (
                table.row_count > 0
                and missing_id_count == 0
                and dup_keys == 0
                and distinct_ids == table.row_count
            )

            # Evaluate patient-level multiplicity ONLY on clinical/primary/follow-up tables
            # (multiple medication rows in 1:N medication tables do NOT imply repeated patients).
            if kind in PATIENT_ID_KINDS and distinct_ids > 0 and table.role != "medication_table":
                has_verified_patient_id = True
                if kind == "patient_id_dictionary_verified":
                    has_dict_verified_patient_id = True
                if dup_keys > 0:
                    has_repeated_per_patient = True
                if table.role == "main_clinical_table" and is_unique_in_table:
                    observed_primary_table_id_unique = True

            obs_unit = _infer_observational_unit(table, kinds_present, max_m)
            notes: list[str] = []
            if kind == "patient_id_dictionary_verified":
                notes.append(
                    "Dictionary defines identifier as unique patient ID; observed table uniqueness verified separately from underlying EHR re-admission linkage assumptions."
                )
            if dup_keys > 0 and table.role == "main_clinical_table":
                notes.append(f"Repeated identifier values detected across {dup_keys} keys in main clinical table.")
            if missing_id_count > 0:
                notes.append(f"Missing identifier count: {missing_id_count}.")
            if excl_dups > 0:
                notes.append(f"Exact duplicate rows detected ({excl_dups} excluding row-index cols).")

            audit_records.append(
                IdentifierAuditRecord(
                    table_name=table.table_name,
                    table_role=table.role,
                    inferred_observational_unit=obs_unit,
                    identifier_column=r.original_column_name,
                    identifier_kind=kind,
                    identifier_evidence_source=ev_source,
                    dictionary_definition=r.dictionary_definition,
                    observed_uniqueness_in_table=is_unique_in_table,
                    total_records=table.row_count,
                    distinct_identifiers=distinct_ids,
                    missing_identifier_count=missing_id_count,
                    duplicate_identifier_keys=dup_keys,
                    duplicate_identifier_excess_rows=dup_excess,
                    records_per_id_min=min(mults) if mults else None,
                    records_per_id_median=float(np.median(mults)) if mults else None,
                    records_per_id_p95=float(np.percentile(mults, 95)) if mults else None,
                    records_per_id_max=max_m,
                    records_per_id_mean=float(np.mean(mults)) if mults else None,
                    repeated_identifiers_gt1_count=dup_keys,
                    exact_duplicate_rows_all_cols=all_dups,
                    exact_duplicate_rows_excl_index=excl_dups,
                    notes=notes,
                )
            )

        if not id_candidates:
            obs_unit = _infer_observational_unit(table, [], None)
            audit_records.append(
                IdentifierAuditRecord(
                    table_name=table.table_name,
                    table_role=table.role,
                    inferred_observational_unit=obs_unit,
                    identifier_column="(none_detected)",
                    identifier_kind="none",
                    identifier_evidence_source="none",
                    dictionary_definition="",
                    observed_uniqueness_in_table=False,
                    total_records=table.row_count,
                    distinct_identifiers=0,
                    missing_identifier_count=table.row_count,
                    duplicate_identifier_keys=0,
                    duplicate_identifier_excess_rows=0,
                    records_per_id_min=None,
                    records_per_id_median=None,
                    records_per_id_p95=None,
                    records_per_id_max=None,
                    records_per_id_mean=None,
                    repeated_identifiers_gt1_count=0,
                    exact_duplicate_rows_all_cols=all_dups,
                    exact_duplicate_rows_excl_index=excl_dups,
                    notes=["No candidate patient or episode identifier column detected."],
                )
            )

        max_mult_table = max(
            (r.records_per_id_max for r in audit_records if r.table_name == table.table_name and r.records_per_id_max is not None),
            default=None,
        )
        table_summaries[table.table_name] = {
            "table_role": table.role,
            "row_count": table.row_count,
            "column_count": table.column_count,
            "exact_duplicate_rows_all_cols": all_dups,
            "exact_duplicate_rows_excl_index": excl_dups,
            "observational_unit": _infer_observational_unit(table, kinds_present, max_mult_table),
            "identifier_kinds": sorted(set(kinds_present)),
        }

    primary_tables = [t for t in data_tables if t.role == "main_clinical_table"]
    primary_summary = table_summaries.get(primary_tables[0].table_name, {}) if primary_tables else {}
    primary_kinds = set(primary_summary.get("identifier_kinds", []))
    has_episode_only_limitation = (
        not (primary_kinds & PATIENT_ID_KINDS) and bool(primary_kinds & EPISODE_ID_KINDS)
    )

    if has_dict_verified_patient_id:
        patient_id_evidence_source = "dictionary_confirmed"
        if observed_primary_table_id_unique and not has_repeated_per_patient:
            patient_grouping_status = "FEASIBLE_DICTIONARY_VERIFIED_PATIENT_ID"
            patient_grouping_note = (
                "Dictionary confirms patient-unique identifier semantics and primary table records are "
                "1:1 unique on this identifier (0 duplicates, 0 missing)."
            )
        else:
            patient_grouping_status = "FEASIBLE_PATIENT_ID_WITH_DUPLICATE_OR_MISSING_ROWS"
            patient_grouping_note = (
                "Dictionary confirms patient-unique identifier semantics, but repeated or missing IDs "
                "were observed in clinical records; group-aware splitting by identifier is required."
            )
    elif has_verified_patient_id:
        patient_id_evidence_source = "column_name_heuristic"
        patient_grouping_status = "FEASIBLE_PATIENT_ID_HEURISTIC_CANDIDATE"
        patient_grouping_note = (
            "Candidate patient-level identifier inferred from column naming; confirm dictionary definition before Step 04 splitting."
        )
    elif has_episode_only_limitation:
        patient_id_evidence_source = "none"
        patient_grouping_status = "MAJOR_LIMITATION_EPISODE_ID_ONLY"
        patient_grouping_note = (
            "No dictionary definition or patient-level identifier verified; identifier naming suggests "
            "hospitalization/episode level only, so patient-grouped splitting cannot be guaranteed."
        )
    else:
        patient_id_evidence_source = "none"
        patient_grouping_status = "NOT_FEASIBLE_NO_IDENTIFIER"
        patient_grouping_note = (
            "Neither patient-level nor episode-level identifier columns were verified."
        )

    distinction_note = (
        "Observed uniqueness verifies only that the identifier column has distinct values per row "
        "within the exported table. Inferring that each row corresponds to a completely independent "
        "underlying individual relies on the official dataset curation claim/dictionary definition "
        "that one index admission per unique patient was retained (an EHR 'inpatient.number' can "
        "otherwise encode separate admissions for the same person if unlinked in hospital records)."
    )

    # Cross-table relational integrity checks across shared normalized identifier keys.
    relational_checks: list[dict[str, Any]] = []
    table_names = [t.table_name for t in data_tables]
    for i in range(len(table_names)):
        for j in range(i + 1, len(table_names)):
            t_left = table_names[i]
            t_right = table_names[j]
            left_keys = {k for (tbl, k) in table_key_maps if tbl == t_left}
            right_keys = {k for (tbl, k) in table_key_maps if tbl == t_right}
            for shared_key in sorted(left_keys & right_keys):
                l_counts = table_key_maps[(t_left, shared_key)]
                r_counts = table_key_maps[(t_right, shared_key)]
                l_set = set(l_counts)
                r_set = set(r_counts)
                matched = len(l_set & r_set)
                relational_checks.append(
                    {
                        "left_table": t_left,
                        "right_table": t_right,
                        "join_key_normalized": shared_key,
                        "left_distinct_keys": len(l_set),
                        "right_distinct_keys": len(r_set),
                        "matched_keys": matched,
                        "left_only_unmatched_keys": len(l_set - r_set),
                        "right_only_unmatched_keys": len(r_set - l_set),
                        "observed_cardinality": _compute_cardinality(l_counts, r_counts),
                    }
                )

    logger.info(
        "STAGE",
        f"Stage E completed: {len(audit_records)} identifier checks, "
        f"{len(relational_checks)} cross-table integrity checks, status={patient_grouping_status}.",
    )

    return {
        "identifier_audit_records": audit_records,
        "table_summaries": table_summaries,
        "relational_integrity_checks": relational_checks,
        "patient_identity_assessment": {
            "patient_id_verified": has_verified_patient_id,
            "patient_id_evidence_source": patient_id_evidence_source,
            "observed_primary_table_id_unique": observed_primary_table_id_unique,
            "repeated_records_per_patient": has_repeated_per_patient,
            "hospitalization_id_only_limitation": has_episode_only_limitation,
            "patient_grouped_evaluation_feasibility": patient_grouping_status,
            "methodological_note": patient_grouping_note,
            "distinction_note": distinction_note,
        },
    }
