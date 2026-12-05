"""Tests for Stage I preliminary discharge-time data leakage audit."""

from __future__ import annotations

from pathlib import Path

from dataset_inspection.dictionary_schema import audit_schema_and_dictionary
from dataset_inspection.inventory import discover_and_load_dataset
from dataset_inspection.leakage import PRELIMINARY_LEAKAGE_CLASSES, audit_preliminary_leakage


def test_preliminary_leakage_classifications(
    fixtures_root: Path, make_test_config, silent_logger
) -> None:
    """Verify all leakage categories and conservative handling of undocumented timing."""
    cfg = make_test_config(fixtures_root / "synthetic_zigong")
    inv = discover_and_load_dataset(cfg.data_dir, cfg, silent_logger)
    sch = audit_schema_and_dictionary(inv["loaded_tables"], cfg, silent_logger)
    leak = audit_preliminary_leakage(sch["schema_records"], sch["dictionary_index"], silent_logger)

    by_col = {
        (r.table_name, r.original_column_name): r for r in leak["leakage_records"]
    }

    for rec in leak["leakage_records"]:
        assert rec.preliminary_classification in PRELIMINARY_LEAKAGE_CLASSES

    assert by_col[("dat.csv", "inpatient.number")].preliminary_classification == "Likely identifier"
    assert by_col[("dat.csv", "re.admission.within.28.days")].preliminary_classification == "Likely outcome"
    assert by_col[("dat.csv", "death.within.6.months")].preliminary_classification == "Likely outcome"
    assert (
        by_col[("dat.csv", "re.admission.time..days.from.admission.")].preliminary_classification
        == "Likely post-prediction information"
    )
    assert by_col[("dat.csv", "follow.up.status")].preliminary_classification == "Likely post-prediction information"
    # Undocumented timing on lab creatinine -> Timing verification required
    assert (
        by_col[("dat.csv", "creatinine.enzymatic.method")].preliminary_classification
        == "Timing verification required"
    )
    # Confirmed admission timing on age -> No obvious leakage detected
    assert by_col[("dat.csv", "age")].preliminary_classification == "No obvious leakage detected"
    # Unknown undocumented mystery column -> Unresolved
    assert by_col[("dat.csv", "undocumented.mystery.field")].preliminary_classification == "Unresolved"
