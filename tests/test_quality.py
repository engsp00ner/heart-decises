"""Tests for Stage H data quality checks and nuanced clinical interpretations."""

from __future__ import annotations

from pathlib import Path

from dataset_inspection.dictionary_schema import audit_schema_and_dictionary
from dataset_inspection.inventory import discover_and_load_dataset
from dataset_inspection.quality import audit_data_quality


def test_quality_audit_flags_and_unit_verification(
    fixtures_root: Path, make_test_config, silent_logger
) -> None:
    """Verify mixed types, constant/near-constant, dates, duplicate cols, and nuanced quality flags."""
    cfg = make_test_config(fixtures_root / "synthetic_zigong")
    inv = discover_and_load_dataset(cfg.data_dir, cfg, silent_logger)
    sch = audit_schema_and_dictionary(inv["loaded_tables"], cfg, silent_logger)
    qual = audit_data_quality(inv["loaded_tables"], sch["schema_records"], cfg, silent_logger)

    issues_by_col: dict[str, list] = {}
    for iss in qual["quality_issues"]:
        issues_by_col.setdefault(iss.column_name, []).append(iss)

    cats_by_col = {col: {i.issue_category for i in lst} for col, lst in issues_by_col.items()}

    # Documented unit -> impossible clinical value caught on age (-5, 150)
    assert "POTENTIALLY_IMPOSSIBLE_CLINICAL_VALUE" in cats_by_col["age"]
    # Undocumented unit -> clinical bounds safely skipped
    assert "UNDOCUMENTED_UNIT_CLINICAL_RANGE_SKIPPED" in cats_by_col["temperature"]
    # Mixed types, inline unit text, and statistical 3xIQR extreme separated on creatinine
    assert "MIXED_DATA_TYPES" in cats_by_col["creatinine.enzymatic.method"]
    assert "POTENTIAL_UNIT_INCONSISTENCY" in cats_by_col["creatinine.enzymatic.method"]
    assert "STATISTICAL_EXTREME_VALUE" in cats_by_col["creatinine.enzymatic.method"]
    # Constant & near-constant clinical variables flagged as INFO non-error observations
    assert "CONSTANT_COLUMN" in cats_by_col["hypertension"]
    assert "NEAR_CONSTANT_COLUMN" in cats_by_col["rare.comorbidity"]
    # Invalid dates & implausible year
    assert "INVALID_DATE_FORMAT" in cats_by_col["admission.date"]
    assert "IMPLAUSIBLE_DATE_YEAR" in cats_by_col["admission.date"]
    # Valid descriptive categorical text is NOT flagged as an encoding error
    assert "admission.way" not in cats_by_col
    assert "unusual.binary.flag" not in cats_by_col
    # Case/whitespace variants on gender still caught
    assert "UNEXPECTED_CATEGORICAL_VALUE" in cats_by_col["gender"]
    # Duplicate columns
    dup_flags = [i for i in qual["quality_issues"] if i.issue_category == "SUSPICIOUS_DUPLICATE_COLUMN"]
    assert len(dup_flags) >= 1
    assert "LVEF" in dup_flags[0].column_name
    assert "LVEF.duplicate.copy" in dup_flags[0].column_name
