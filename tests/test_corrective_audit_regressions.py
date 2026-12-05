"""Dedicated regression tests covering all 6 Step 02 Final Corrective Audit requirements."""

from __future__ import annotations

from pathlib import Path

from dataset_inspection.dictionary_schema import audit_schema_and_dictionary
from dataset_inspection.identity_integrity import audit_identity_and_integrity
from dataset_inspection.inventory import discover_and_load_dataset
from dataset_inspection.leakage import audit_preliminary_leakage
from dataset_inspection.outcomes import validate_outcomes
from dataset_inspection.pipeline import run_phase_02_pipeline
from dataset_inspection.quality import audit_data_quality


def test_issue_1_dictionary_verified_patient_id_override_and_uniqueness(
    fixtures_root: Path, make_test_config, silent_logger
) -> None:
    """Issue 1: Official dictionary 'The patient unique ID' overrides column-name heuristic on inpatient.number."""
    cfg = make_test_config(fixtures_root / "edge_cases" / "unique_dictionary_patient_id")
    res = run_phase_02_pipeline(cfg)
    payload = res["inspection_payload"]

    ident = payload["identity_and_integrity"]
    p_eval = ident["patient_identity_assessment"]
    assert p_eval["patient_id_verified"] is True
    assert p_eval["patient_id_evidence_source"] == "dictionary_confirmed"
    assert p_eval["observed_primary_table_id_unique"] is True
    assert p_eval["repeated_records_per_patient"] is False
    assert p_eval["hospitalization_id_only_limitation"] is False
    assert p_eval["patient_grouped_evaluation_feasibility"] == "FEASIBLE_DICTIONARY_VERIFIED_PATIENT_ID"
    assert "underlying" in p_eval["distinction_note"].lower()

    id_rec = ident["identifier_audit_records"][0]
    assert id_rec["identifier_column"] == "inpatient.number"
    assert id_rec["identifier_kind"] == "patient_id_dictionary_verified"
    assert id_rec["observed_uniqueness_in_table"] is True

    # Because patient ID is dictionary-verified and 1:1 unique, Wilson CI is justified and computed
    r28 = [r for r in payload["outcomes"]["outcome_records"] if r["exact_column_name"] == "re.admission.within.28.days"][0]
    assert r28["ci_status"] == "WILSON_95_INDEPENDENT_JUSTIFIED"
    assert r28["wilson_ci_95_lower"] is not None


def test_issue_2_primary_outcome_temporal_origin_and_los_diagnostics(
    fixtures_root: Path, make_test_config, silent_logger
) -> None:
    """Issue 2: Never infer binary origin from timing column name; evaluate admission vs discharge via timing & LOS."""
    cfg = make_test_config(fixtures_root / "edge_cases" / "unique_dictionary_patient_id")
    inv = discover_and_load_dataset(cfg.data_dir, cfg, silent_logger)
    sch = audit_schema_and_dictionary(inv["loaded_tables"], cfg, silent_logger)
    ident = audit_identity_and_integrity(inv["loaded_tables"], sch["schema_records"], cfg, silent_logger)
    out = validate_outcomes(
        inv["loaded_tables"], sch["schema_records"], sch["dictionary_index"], ident, cfg, silent_logger
    )

    r28 = [r for r in out["outcome_records"] if r.exact_column_name == "re.admission.within.28.days"][0]
    assert r28.observation_window == "28 days"
    assert r28.follow_up_starting_point == "AMBIGUOUS_IN_DICTIONARY_ORIGIN_UNSPECIFIED"

    # In unique_dictionary_patient_id: U1(LOS=8,T=30->d=22), U2(LOS=12,T=34->d=22), U6(LOS=9,T=25->d=16)
    # T_adm > 28 occurs twice, while ALL delta_from_discharge are in [0, 28]!
    td = out["temporal_origin_diagnostics"][0]
    assert td["admission_origin_hypothesis"]["n_time_from_admission_gt_28"] == 2
    assert td["discharge_origin_hypothesis"]["n_delta_from_discharge_0_to_28"] == 3
    assert td["discharge_origin_hypothesis"]["n_delta_from_discharge_gt_28"] == 0
    assert td["empirical_origin_diagnostic"] == "CONSISTENT_WITH_DISCHARGE_ORIGIN_NOT_ADMISSION_ORIGIN"
    assert "not reconstructed" in td["target_preservation_note"].lower()


def test_issue_3_multicategorical_in_hospital_outcome_encoding(
    fixtures_root: Path, make_test_config, silent_logger
) -> None:
    """Issue 3: Distinguish Alive, In-hospital death, DischargeAgainstOrder, and unknown without binary coercion."""
    cfg = make_test_config(fixtures_root / "synthetic_zigong")
    inv = discover_and_load_dataset(cfg.data_dir, cfg, silent_logger)
    sch = audit_schema_and_dictionary(inv["loaded_tables"], cfg, silent_logger)
    ident = audit_identity_and_integrity(inv["loaded_tables"], sch["schema_records"], cfg, silent_logger)
    out = validate_outcomes(
        inv["loaded_tables"], sch["schema_records"], sch["dictionary_index"], ident, cfg, silent_logger
    )

    inhosp = [r for r in out["outcome_records"] if r.exact_column_name == "outcome.during.hospitalization"][0]
    assert inhosp.outcome_type == "multicategorical_in_hospital_outcome"
    assert inhosp.category_breakdown == {
        "alive_at_discharge": 114,
        "in_hospital_death": 2,
        "transfer_or_alternative_discharge": 3,
        "unknown_or_unsupported_category": 1,
    }
    assert inhosp.valid_outcome_denominator == 119
    assert inhosp.alternative_discharge_count == 3
    assert inhosp.unrecognized_code_count == 1
    assert any(
        m["in_hospital_group"] == "transfer_or_alternative_discharge" and m["count"] == 3
        for m in out["multicategorical_dispositions"]
    )


def test_issue_4_cross_horizon_consistency_and_mortality_overlap_diagnostics(
    fixtures_root: Path, make_test_config, silent_logger
) -> None:
    """Issue 4: Verify cumulative justification, 2x2 counts, discordant mortality diagnostics, and non-alteration."""
    cfg = make_test_config(fixtures_root / "synthetic_zigong")
    inv = discover_and_load_dataset(cfg.data_dir, cfg, silent_logger)
    sch = audit_schema_and_dictionary(inv["loaded_tables"], cfg, silent_logger)
    ident = audit_identity_and_integrity(inv["loaded_tables"], sch["schema_records"], cfg, silent_logger)
    out = validate_outcomes(
        inv["loaded_tables"], sch["schema_records"], sch["dictionary_index"], ident, cfg, silent_logger
    )

    r28_3m = [
        c
        for c in out["cross_horizon_checks"]
        if "28_day_readmission == 1 implies 3_month_readmission == 1" in c["check_name"]
    ][0]
    assert r28_3m["both_positive_1_1"] > 0
    assert r28_3m["contradiction_count"] == 1
    assert "CUMULATIVE_NESTING_SUPPORTED" in r28_3m["cumulative_check_justified_by_definition"]
    assert r28_3m["discordant_diagnostics"]["discordant_with_28d_mortality"] == 1
    assert "preserved unaltered" in r28_3m["methodological_implications"].lower()


def test_issue_5_dictionary_semantics_labs_comorbidities_admin_and_8_fields(
    fixtures_root: Path, make_test_config, silent_logger
) -> None:
    """Issue 5: Dictionary semantics prevent false Hospitalization/Lab errors and emit all 8 audit fields."""
    cfg = make_test_config(fixtures_root / "synthetic_zigong")
    inv = discover_and_load_dataset(cfg.data_dir, cfg, silent_logger)
    sch = audit_schema_and_dictionary(inv["loaded_tables"], cfg, silent_logger)
    leak = audit_preliminary_leakage(sch["schema_records"], sch["dictionary_index"], silent_logger)

    by_col = {r.original_column_name: r for r in sch["schema_records"] if r.table_name == "dat.csv"}
    leak_by_col = {r.original_column_name: r for r in leak["leakage_records"] if r.table_name == "dat.csv"}

    # Comorbidities with 'liver' or 'heart failure' must stay Comorbidities (NOT Labs/Cardiac)
    assert by_col["liver.disease"].provisional_category == "Comorbidities"
    assert by_col["congestive.heart.failure"].provisional_category == "Comorbidities"
    assert by_col["leukemia"].provisional_category == "Comorbidities"

    # Labs mentioning 'measured at admission' in definition must stay Labs (NOT Hospitalization info)
    assert by_col["prothrombin.time"].provisional_category == "Laboratory tests"
    assert by_col["prothrombin.time"].documented_unit == "seconds"
    assert "admission" in by_col["prothrombin.time"].documented_timing.lower()
    assert by_col["white.blood.cell"].provisional_category == "Laboratory tests"
    assert by_col["white.blood.cell"].documented_unit == "10^9/L"

    # Discharge vs Hospitalization vs Follow-up vs Outcome
    assert by_col["DestinationDischarge"].provisional_category == "Discharge information"
    assert by_col["dischargeDay"].provisional_category == "Discharge information"
    assert by_col["admission.way"].provisional_category == "Hospitalization information"
    assert by_col["discharge.department"].evidence_source == "dictionary_and_name_confirmed"
    assert by_col["re.admission.time..days.from.admission."].provisional_category == "Follow-up variables"
    assert by_col["re.admission.time..days.from.admission."].evidence_source == "dictionary_and_name_confirmed"
    assert by_col["re.admission.within.28.days"].provisional_category == "Outcome variables"

    # All 8 separated fields present in serialized schema and leakage dicts
    required_8_keys = {
        "clinical_category",
        "variable_type",
        "documented_measurement_timing",
        "identifier_status",
        "outcome_status",
        "potential_leakage_status",
        "evidence_source",
        "confidence_level",
    }
    schema_dict = by_col["prothrombin.time"].to_dict()
    leak_dict = leak_by_col["prothrombin.time"].to_dict()
    assert required_8_keys <= set(schema_dict.keys())
    assert required_8_keys <= set(leak_dict.keys())
    assert schema_dict["potential_leakage_status"] == leak_dict["potential_leakage_status"]


def test_issue_6_data_quality_interpretations_non_error_classifications(
    fixtures_root: Path, make_test_config, silent_logger
) -> None:
    """Issue 6: Clinical sparsity, descriptive categories, skewed tails, and wide biomarker spans are non-error INFO."""
    cfg = make_test_config(fixtures_root / "synthetic_zigong")
    inv = discover_and_load_dataset(cfg.data_dir, cfg, silent_logger)
    sch = audit_schema_and_dictionary(inv["loaded_tables"], cfg, silent_logger)
    qual = audit_data_quality(inv["loaded_tables"], sch["schema_records"], cfg, silent_logger)

    by_cat_col = {(i.issue_category, i.column_name): i for i in qual["quality_issues"]}

    # Constant clinical comorbidity -> INFO, LOW_PREVALENCE_OR_ZERO_VARIANCE...
    const_htn = by_cat_col[("CONSTANT_COLUMN", "hypertension")]
    assert const_htn.severity == "INFO"
    assert const_htn.finding_interpretation == "LOW_PREVALENCE_OR_ZERO_VARIANCE_CLINICAL_OBSERVATION_NOT_DATA_ERROR"

    # Near-constant clinical comorbidity -> INFO
    near_rare = by_cat_col[("NEAR_CONSTANT_COLUMN", "rare.comorbidity")]
    assert near_rare.severity == "INFO"
    assert near_rare.finding_interpretation == "LOW_PREVALENCE_OR_ZERO_VARIANCE_CLINICAL_OBSERVATION_NOT_DATA_ERROR"

    # Statistical tail -> INFO with skewness, NOT treated as error
    stat_ext = by_cat_col[("STATISTICAL_EXTREME_VALUE", "creatinine.enzymatic.method")]
    assert stat_ext.severity == "INFO"
    assert stat_ext.finding_interpretation == "HEAVY_TAILED_BIOMARKER_OR_STATISTICAL_TAIL_NOT_DATA_ERROR"
    assert "skewness=" in stat_ext.evidence_summary

    # Wide biomarker span (>1000x) on BNP -> INFO / LOW confidence
    bnp_span = by_cat_col[("POTENTIAL_UNIT_INCONSISTENCY", "BNP")]
    assert bnp_span.severity == "INFO"
    assert bnp_span.confidence_level == "LOW"
    assert bnp_span.finding_interpretation == "WIDE_DYNAMIC_RANGE_BIOMARKER_NOT_AUTOMATIC_UNIT_ERROR"

    # Inline unit text contamination on creatinine -> still HIGH severity
    creat_unit = by_cat_col[("POTENTIAL_UNIT_INCONSISTENCY", "creatinine.enzymatic.method")]
    assert creat_unit.severity == "HIGH"
    assert creat_unit.finding_interpretation == "INLINE_UNIT_TEXT_CONTAMINATION"

    # Short alias 'hr' must NOT falsely match 'prothrombin.time'
    assert ("UNDOCUMENTED_UNIT_CLINICAL_RANGE_SKIPPED", "prothrombin.time") not in by_cat_col
