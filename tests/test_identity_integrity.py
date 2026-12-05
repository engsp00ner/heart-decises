"""Tests for Stage E patient identity, dictionary overrides, duplicates, and relational integrity."""

from __future__ import annotations

from pathlib import Path

from dataset_inspection.dictionary_schema import audit_schema_and_dictionary
from dataset_inspection.identity_integrity import audit_identity_and_integrity
from dataset_inspection.inventory import discover_and_load_dataset


def test_dictionary_verified_patient_id_with_duplicates_and_relational_joins(
    fixtures_root: Path, make_test_config, silent_logger
) -> None:
    """Verify dictionary patient ID semantics, duplicate/missing counts, and N:M join checks."""
    cfg = make_test_config(fixtures_root / "synthetic_zigong")
    inv = discover_and_load_dataset(cfg.data_dir, cfg, silent_logger)
    schema = audit_schema_and_dictionary(inv["loaded_tables"], cfg, silent_logger)
    ident = audit_identity_and_integrity(
        inv["loaded_tables"], schema["schema_records"], cfg, silent_logger
    )

    patient_eval = ident["patient_identity_assessment"]
    assert patient_eval["patient_id_verified"] is True
    assert patient_eval["patient_id_evidence_source"] == "dictionary_confirmed"
    assert patient_eval["observed_primary_table_id_unique"] is False
    assert patient_eval["repeated_records_per_patient"] is True
    assert (
        patient_eval["patient_grouped_evaluation_feasibility"]
        == "FEASIBLE_PATIENT_ID_WITH_DUPLICATE_OR_MISSING_ROWS"
    )
    assert "observed uniqueness" in patient_eval["distinction_note"].lower()

    dat_id = [
        r
        for r in ident["identifier_audit_records"]
        if r.table_name == "dat.csv" and r.identifier_column == "inpatient.number"
    ][0]
    assert dat_id.identifier_kind == "patient_id_dictionary_verified"
    assert dat_id.identifier_evidence_source == "dictionary_confirmed"
    assert dat_id.observed_uniqueness_in_table is False
    assert "diabetes" not in {
        r.identifier_column
        for r in ident["identifier_audit_records"]
        if r.table_name == "dat.csv"
    }
    assert dat_id.total_records == 120
    assert dat_id.missing_identifier_count == 2
    assert dat_id.repeated_identifiers_gt1_count == 3  # SYNTH-HOSP-0001, 0002, and duplicated last row
    assert dat_id.exact_duplicate_rows_all_cols == 1
    assert dat_id.exact_duplicate_rows_excl_index == 1

    med_join = [
        chk
        for chk in ident["relational_integrity_checks"]
        if {chk["left_table"], chk["right_table"]} == {"dat.csv", "dat_md.csv"}
    ][0]
    assert med_join["observed_cardinality"] == "N:M"
    assert med_join["right_only_unmatched_keys"] == 3 or med_join["left_only_unmatched_keys"] == 3


def test_episode_id_only_without_dictionary_limitation(
    fixtures_root: Path, make_test_config, silent_logger
) -> None:
    """Verify unverified episode-only identifiers still flag MAJOR_LIMITATION_EPISODE_ID_ONLY."""
    cfg = make_test_config(fixtures_root / "edge_cases" / "episode_id_only")
    inv = discover_and_load_dataset(cfg.data_dir, cfg, silent_logger)
    sch = audit_schema_and_dictionary(inv["loaded_tables"], cfg, silent_logger)
    ident = audit_identity_and_integrity(
        inv["loaded_tables"], sch["schema_records"], cfg, silent_logger
    )
    patient_eval = ident["patient_identity_assessment"]
    assert patient_eval["patient_id_verified"] is False
    assert patient_eval["hospitalization_id_only_limitation"] is True
    assert patient_eval["patient_grouped_evaluation_feasibility"] == "MAJOR_LIMITATION_EPISODE_ID_ONLY"


def test_patient_id_clustered_vs_independent_detection(
    fixtures_root: Path, make_test_config, silent_logger
) -> None:
    """Verify repeated hospitalizations per patient_id are accurately distinguished."""
    cfg_clust = make_test_config(fixtures_root / "edge_cases" / "clustered_patient_id")
    inv_c = discover_and_load_dataset(cfg_clust.data_dir, cfg_clust, silent_logger)
    sch_c = audit_schema_and_dictionary(inv_c["loaded_tables"], cfg_clust, silent_logger)
    id_c = audit_identity_and_integrity(
        inv_c["loaded_tables"], sch_c["schema_records"], cfg_clust, silent_logger
    )
    assert id_c["patient_identity_assessment"]["patient_id_verified"] is True
    assert id_c["patient_identity_assessment"]["repeated_records_per_patient"] is True

    cfg_ind = make_test_config(fixtures_root / "edge_cases" / "independent_patient_id")
    inv_i = discover_and_load_dataset(cfg_ind.data_dir, cfg_ind, silent_logger)
    sch_i = audit_schema_and_dictionary(inv_i["loaded_tables"], cfg_ind, silent_logger)
    id_i = audit_identity_and_integrity(
        inv_i["loaded_tables"], sch_i["schema_records"], cfg_ind, silent_logger
    )
    assert id_i["patient_identity_assessment"]["patient_id_verified"] is True
    assert id_i["patient_identity_assessment"]["repeated_records_per_patient"] is False
    assert id_i["patient_identity_assessment"]["observed_primary_table_id_unique"] is True
