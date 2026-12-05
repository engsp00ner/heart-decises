"""Tests for Stage G descriptive missingness tiers, provisional tokens, and co-missingness."""

from __future__ import annotations

from pathlib import Path

from dataset_inspection.dictionary_schema import audit_schema_and_dictionary
from dataset_inspection.inventory import discover_and_load_dataset
from dataset_inspection.missingness import analyze_missingness, classify_missingness_tier


def test_missingness_tier_boundaries() -> None:
    """Verify exact descriptive missingness tier boundaries."""
    assert classify_missingness_tier(0.0) == "Complete"
    assert classify_missingness_tier(0.1) == "Low"
    assert classify_missingness_tier(5.0) == "Low"
    assert classify_missingness_tier(5.01) == "Moderate"
    assert classify_missingness_tier(20.0) == "Moderate"
    assert classify_missingness_tier(20.01) == "Substantial"
    assert classify_missingness_tier(40.0) == "Substantial"
    assert classify_missingness_tier(40.01) == "High"
    assert classify_missingness_tier(70.0) == "High"
    assert classify_missingness_tier(70.01) == "Very high"
    assert classify_missingness_tier(100.0) == "Very high"


def test_missingness_tokens_completely_missing_and_comissing_clusters(
    fixtures_root: Path, make_test_config, silent_logger
) -> None:
    """Verify provisional missing tokens, completely missing column, and exact co-missing blocks."""
    cfg = make_test_config(fixtures_root / "synthetic_zigong")
    inv = discover_and_load_dataset(cfg.data_dir, cfg, silent_logger)
    sch = audit_schema_and_dictionary(inv["loaded_tables"], cfg, silent_logger)
    miss = analyze_missingness(inv["loaded_tables"], sch["schema_records"], cfg, silent_logger)

    by_col = {
        (r.table_name, r.original_column_name): r for r in miss["variable_missingness"]
    }

    lactate = by_col[("dat.csv", "lactate")]
    assert lactate.is_completely_missing is True
    assert lactate.pct_missing == 100.0
    assert lactate.missingness_tier == "Very high"

    prov = by_col[("dat.csv", "provisional.missing.lab")]
    assert prov.provisional_tokens_detected is True
    assert prov.n_provisional_tokens > 0
    assert prov.n_empty_blank > 0
    assert prov.n_total_missing == prov.n_empty_blank + prov.n_provisional_tokens

    clusters = miss["co_missing_clusters"]
    assert any(
        {"BNP", "troponin"} <= set(c["variables"]) for c in clusters
    )
    assert "NO_MCAR_MAR_MNAR" in miss["missingness_mechanism_note"]
