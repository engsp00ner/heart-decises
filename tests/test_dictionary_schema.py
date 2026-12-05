"""Tests for Stage D dictionary auditing, schema profiling, and provenance distinction."""

from __future__ import annotations

from pathlib import Path

from dataset_inspection.dictionary_schema import audit_schema_and_dictionary
from dataset_inspection.inventory import discover_and_load_dataset


def test_schema_dictionary_matching_and_provenance(
    fixtures_root: Path, make_test_config, silent_logger
) -> None:
    """Verify dictionary matching, numeric parse rate, provenance, and undocumented restrictions."""
    cfg = make_test_config(fixtures_root / "synthetic_zigong")
    inv = discover_and_load_dataset(cfg.data_dir, cfg, silent_logger)
    schema = audit_schema_and_dictionary(inv["loaded_tables"], cfg, silent_logger)

    by_col = {
        (r.table_name, r.original_column_name): r for r in schema["schema_records"]
    }

    age_rec = by_col[("dat.csv", "age")]
    assert age_rec.dictionary_matched is True
    assert age_rec.documented_unit == "years"
    assert age_rec.provisional_category == "Demographics"
    assert age_rec.classification_source == "dictionary_confirmed"
    assert age_rec.numeric_parse_success_rate == 1.0

    creat_rec = by_col[("dat.csv", "creatinine.enzymatic.method")]
    assert 0.9 < creat_rec.numeric_parse_success_rate < 1.0
    assert creat_rec.inferred_data_type == "numeric_with_parse_failures"

    mystery_rec = by_col[("dat.csv", "undocumented.mystery.field")]
    assert mystery_rec.dictionary_matched is False
    assert mystery_rec.provisional_category == "Unknown or unresolved"
    assert mystery_rec.classification_source == "unresolved"
    assert mystery_rec.step_03_eligibility_status == "UNDOCUMENTED_REQUIRES_DICTIONARY_VERIFICATION"

    med_rec = by_col[("dat_md.csv", "Drug_name")]
    assert med_rec.provisional_category == "Medication information"
    assert med_rec.classification_source == "heuristic_pattern"

    diab_rec = by_col[("dat.csv", "diabetes")]
    assert diab_rec.provisional_category == "Comorbidities"
    assert diab_rec.classification_source == "dictionary_confirmed"
