"""Tests for Stage C dataset discovery, file loading, header auditing, and malformed handling."""

from __future__ import annotations

from pathlib import Path

from dataset_inspection.inventory import discover_and_load_dataset


def test_discover_and_load_synthetic_formats(fixtures_root: Path, make_test_config, silent_logger) -> None:
    """Verify CSV, multi-sheet Excel, dictionary, medication, and README discovery."""
    cfg = make_test_config(fixtures_root / "synthetic_zigong")
    res = discover_and_load_dataset(cfg.data_dir, cfg, silent_logger)

    inv_by_name = {r.relative_path: r for r in res["inventory_records"]}
    assert inv_by_name["dat.csv"].file_role == "main_clinical_table"
    assert inv_by_name["dat.csv"].load_status == "LOADED"
    assert inv_by_name["dat.csv"].row_count == 120
    assert inv_by_name["dat.csv"].column_count == 40

    assert inv_by_name["dat_md.csv"].file_role == "medication_table"
    assert inv_by_name["dat_dictionary.csv"].file_role == "data_dictionary"
    assert inv_by_name["README_SYNTHETIC.txt"].file_role == "documentation"
    assert inv_by_name["README_SYNTHETIC.txt"].load_status == "NON_TABULAR"

    xlsx_rec = inv_by_name["supplementary_scores.xlsx"]
    assert xlsx_rec.load_status == "LOADED"
    assert xlsx_rec.sheet_names == ["scores", "notes_meta"]

    dim = res["dimension_comparison"]
    assert dim["comparison_status"] == "DISCREPANCY_DETECTED"
    assert dim["observed_primary_rows"] == 120
    assert dim["expected_patient_count"] == 2008


def test_duplicate_and_blank_headers_detected_pre_pandas(
    fixtures_root: Path, make_test_config, silent_logger
) -> None:
    """Verify duplicate and blank/auto headers are caught before pandas renames them."""
    cfg = make_test_config(fixtures_root / "edge_cases" / "duplicate_blank_headers")
    res = discover_and_load_dataset(cfg.data_dir, cfg, silent_logger)
    rec = res["inventory_records"][0]
    table = res["loaded_tables"][0]

    assert rec.duplicate_headers_detected is True
    assert rec.duplicate_header_names == ["age"]
    assert rec.blank_or_malformed_headers_count == 2
    assert [m.original_name for m in table.column_mappings] == [
        "inpatient.number",
        "age",
        "age",
        "",
        "Unnamed: 0",
    ]
    assert len({m.internal_name for m in table.column_mappings}) == 5


def test_empty_malformed_tsv_and_unexpected_files(
    fixtures_root: Path, make_test_config, silent_logger
) -> None:
    """Verify graceful status classification for empty, header-only, corrupt, TSV, and unexpected files."""
    cfg = make_test_config(fixtures_root / "edge_cases" / "empty_and_malformed")
    res = discover_and_load_dataset(cfg.data_dir, cfg, silent_logger)
    inv_by_name = {r.filename: r for r in res["inventory_records"]}

    assert inv_by_name["zero_bytes.csv"].load_status == "EMPTY_FILE"
    assert inv_by_name["header_only.csv"].load_status == "HEADER_ONLY"
    assert inv_by_name["header_only.csv"].row_count == 0
    assert inv_by_name["binary_garbage.csv"].load_status == "UNREADABLE"
    assert inv_by_name["malformed_book.xlsx"].load_status == "MALFORMED"
    assert inv_by_name["unexpected.foo"].is_supported_format is False
    assert inv_by_name["unexpected.foo"].file_role == "unexpected"

    tsv = inv_by_name["tab_delimited.tsv"]
    assert tsv.load_status == "LOADED"
    assert tsv.delimiter_detected == "\\t"
    assert tsv.row_count == 2
    assert tsv.column_count == 3
