"""Tests for Stage F outcome validation, temporal origins, multicategorical outcomes, and Wilson CI gating."""

from __future__ import annotations

from pathlib import Path

from dataset_inspection.dictionary_schema import audit_schema_and_dictionary
from dataset_inspection.identity_integrity import audit_identity_and_integrity
from dataset_inspection.inventory import discover_and_load_dataset
from dataset_inspection.outcomes import validate_outcomes


def test_outcome_validation_unknowns_missing_and_cross_horizon(
    fixtures_root: Path, make_test_config, silent_logger
) -> None:
    """Verify 28-day endpoint fidelity, multicategorical encoding, CI gating, and contradictions."""
    cfg = make_test_config(fixtures_root / "synthetic_zigong")
    inv = discover_and_load_dataset(cfg.data_dir, cfg, silent_logger)
    sch = audit_schema_and_dictionary(inv["loaded_tables"], cfg, silent_logger)
    ident = audit_identity_and_integrity(
        inv["loaded_tables"], sch["schema_records"], cfg, silent_logger
    )
    out = validate_outcomes(
        inv["loaded_tables"],
        sch["schema_records"],
        sch["dictionary_index"],
        ident,
        cfg,
        silent_logger,
    )

    by_col = {r.exact_column_name: r for r in out["outcome_records"]}
    r28 = by_col["re.admission.within.28.days"]
    assert r28.is_primary_candidate_endpoint is True
    assert r28.observation_window == "28 days"
    assert r28.follow_up_starting_point == "AMBIGUOUS_IN_DICTIONARY_ORIGIN_UNSPECIFIED"
    assert r28.readmission_specificity == "UNKNOWN_NOT_ESTABLISHED_IN_DOCUMENTATION"
    assert r28.unrecognized_code_count == 1  # code '9'
    assert r28.total_missing_count == 4  # rows 40, 41, 90, 91
    assert r28.valid_outcome_denominator == r28.positive_count + r28.negative_count
    assert r28.valid_outcome_denominator == 115
    assert r28.wilson_ci_95_lower is None
    assert r28.ci_status == "OMITTED_CLUSTERED_REQUIRES_CLUSTER_AWARE_CI"

    inhosp = by_col["outcome.during.hospitalization"]
    assert inhosp.outcome_type == "multicategorical_in_hospital_outcome"
    assert inhosp.positive_count == 2  # Dead
    assert inhosp.alternative_discharge_count == 3  # DischargeAgainstOrder
    assert inhosp.unrecognized_code_count == 1  # TransferredUnknown
    assert inhosp.valid_outcome_denominator == 119

    r_time = by_col["re.admission.time..days.from.admission."]
    assert r_time.follow_up_starting_point == "Hospital admission (explicit in dictionary)"

    follow_up = by_col["follow.up.status"]
    assert follow_up.outcome_type == "categorical_follow_up"
    assert follow_up.valid_outcome_denominator == 120
    assert follow_up.unrecognized_code_count == 0
    assert follow_up.ci_status == "NOT_APPLICABLE_CATEGORICAL_FOLLOW_UP"

    contradictions = [
        c
        for c in out["cross_horizon_checks"]
        if "28_day_readmission == 1 implies 3_month_readmission == 1" in c["check_name"]
    ]
    assert len(contradictions) == 1
    assert contradictions[0]["contradiction_count"] == 1
    assert contradictions[0]["status"] == "CONTRADICTION_DETECTED"
    assert contradictions[0]["discordant_diagnostics"]["discordant_with_28d_mortality"] == 1


def test_wilson_ci_computed_only_when_patient_id_independent(
    fixtures_root: Path, make_test_config, silent_logger
) -> None:
    """Verify Wilson CI is computed for independent patients and suppressed for clustered or episode-only data."""
    # Clustered -> omitted
    cfg_c = make_test_config(fixtures_root / "edge_cases" / "clustered_patient_id")
    inv_c = discover_and_load_dataset(cfg_c.data_dir, cfg_c, silent_logger)
    sch_c = audit_schema_and_dictionary(inv_c["loaded_tables"], cfg_c, silent_logger)
    id_c = audit_identity_and_integrity(inv_c["loaded_tables"], sch_c["schema_records"], cfg_c, silent_logger)
    out_c = validate_outcomes(
        inv_c["loaded_tables"], sch_c["schema_records"], sch_c["dictionary_index"], id_c, cfg_c, silent_logger
    )
    assert out_c["outcome_records"][0].ci_status == "OMITTED_CLUSTERED_REQUIRES_CLUSTER_AWARE_CI"
    assert out_c["outcome_records"][0].wilson_ci_95_lower is None

    # Episode-only -> omitted
    cfg_e = make_test_config(fixtures_root / "edge_cases" / "episode_id_only")
    inv_e = discover_and_load_dataset(cfg_e.data_dir, cfg_e, silent_logger)
    sch_e = audit_schema_and_dictionary(inv_e["loaded_tables"], cfg_e, silent_logger)
    id_e = audit_identity_and_integrity(inv_e["loaded_tables"], sch_e["schema_records"], cfg_e, silent_logger)
    out_e = validate_outcomes(
        inv_e["loaded_tables"], sch_e["schema_records"], sch_e["dictionary_index"], id_e, cfg_e, silent_logger
    )
    assert out_e["outcome_records"][0].ci_status == "OMITTED_PATIENT_CLUSTERING_UNVERIFIED"
    assert out_e["outcome_records"][0].wilson_ci_95_lower is None

    # Independent -> computed
    cfg_i = make_test_config(fixtures_root / "edge_cases" / "independent_patient_id")
    inv_i = discover_and_load_dataset(cfg_i.data_dir, cfg_i, silent_logger)
    sch_i = audit_schema_and_dictionary(inv_i["loaded_tables"], cfg_i, silent_logger)
    id_i = audit_identity_and_integrity(inv_i["loaded_tables"], sch_i["schema_records"], cfg_i, silent_logger)
    out_i = validate_outcomes(
        inv_i["loaded_tables"], sch_i["schema_records"], sch_i["dictionary_index"], id_i, cfg_i, silent_logger
    )
    rec = out_i["outcome_records"][0]
    assert rec.ci_status == "WILSON_95_INDEPENDENT_JUSTIFIED"
    assert rec.wilson_ci_95_lower is not None
    assert rec.wilson_ci_95_upper is not None
    assert 0.0 < rec.wilson_ci_95_lower < rec.positive_prevalence < rec.wilson_ci_95_upper < 1.0
