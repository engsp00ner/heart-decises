"""Tests for Stages F, G, and H publication-backed inventory, approval gates, and leakage firewall."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from cohort_definition.cohort_builder import extract_modeling_views
from cohort_definition.config import (
    CohortRuleConfig,
    EndpointConfig,
    FigureConfig,
    Phase03Config,
    Phase03GovernanceConfig,
    load_phase_03_config,
)
from cohort_definition.feature_eligibility import (
    ELIGIBLE_CONFIRMED,
    EXCLUDED_IDENTIFIER,
    EXCLUDED_OUTCOME,
    EXCLUDED_OUTCOME_PROXY,
    EXCLUDED_STRUCTURAL_INDEX,
    EXCLUDED_TEMPORAL_LEAKAGE,
    HOLD_CLINICAL_VERIFICATION,
    HOLD_TIMING_VERIFICATION,
    VALID_ELIGIBILITY_STATUSES,
)
from cohort_definition.leakage_firewall import (
    EXPLICITLY_INVESTIGATED_NON_ADMISSION_COLUMNS,
    LeakageFirewallError,
    MANDATORY_PROHIBITED_COLUMNS,
    enforce_approved_modeling_feature_set,
    enforce_predictor_allowlist,
)
from cohort_definition.pipeline import run_phase_03_pipeline
from cohort_definition.publication_evidence import TIMING_WINDOWS_8


def _run_synth(tmp_path: Path):
    project_root = Path(__file__).resolve().parent.parent.parent
    cfg = load_phase_03_config(
        project_root / "configs" / "phase_03_synthetic.yaml",
        overrides={"output_dir": str(tmp_path / "out"), "generate_figures": False},
    )
    return run_phase_03_pipeline(cfg)


def test_complete_clinical_feature_inventory_and_publication_evidence(tmp_path: Path) -> None:
    """Every column of dat.csv must be audited with publication timing windows and clean Phase 02 separation."""
    res = _run_synth(tmp_path)
    inv_rows = res["payload"]["inventory_dicts"]
    assert len(inv_rows) == 64

    required_fields = {
        "original_column_name",
        "normalized_internal_name",
        "source_table",
        "dictionary_definition",
        "clinical_category",
        "clinical_meaning",
        "variable_type",
        "documented_unit",
        "documented_measurement_time",
        "publication_timing_window",
        "publication_evidence_citation",
        "publication_timing_statement",
        "earliest_supported_availability",
        "information_availability_at_prediction_time",
        "clinical_plausibility",
        "potential_leakage_mechanism",
        "identifier_or_outcome_status",
        "evidence_source",
        "evidence_confidence",
        "phase_02_preliminary_discharge_diagnostic",
        "step_03_prediction_setting",
        "final_eligibility_recommendation",
        "inclusion_or_exclusion_rationale",
        "required_preprocessing_in_later_phases",
        "manual_clinical_review_status",
    }
    for row in inv_rows:
        assert required_fields.issubset(set(row.keys()))
        assert row["final_eligibility_recommendation"] in VALID_ELIGIBILITY_STATUSES
        assert row["publication_timing_window"] in TIMING_WINDOWS_8
        assert "Admission-Day Baseline Assessment Prediction" in row["step_03_prediction_setting"]

    by_col = {r["original_column_name"]: r for r in inv_rows}
    # Demographics consistently eligible for FS-A & FS-B even with blank dictionary Timing
    for demo in ("age", "ageCat", "gender"):
        assert by_col[demo]["final_eligibility_recommendation"] == ELIGIBLE_CONFIRMED
        assert by_col[demo]["feature_set_assignment"] == "FS_A_AND_FS_B"
        assert by_col[demo]["publication_timing_window"] == "PRE_ADMISSION_HISTORY"

    # Admission-day vitals and day-one labs belong to FS-B main candidate set
    assert by_col["BMI"]["publication_timing_window"] == "ADMISSION_DAY_MEASUREMENT"
    assert by_col["BMI"]["feature_set_assignment"] == "FS_B_ADMISSION_DAY_MAIN"
    assert by_col["alanine.aminotransferase"]["clinical_category"] == "Liver function"
    assert by_col["alanine.aminotransferase"]["publication_timing_window"] == "DAY_ONE_LABORATORY"
    assert by_col["alanine.aminotransferase"]["feature_set_assignment"] == "FS_B_ADMISSION_DAY_MAIN"
    assert by_col["BNP"]["feature_set_assignment"] == "FS_B_ADMISSION_DAY_MAIN"

    # Acute complications, echo, and inpatient treatments held in FS-C conditional sensitivity ONLY
    for held_fs_c in (
        "acute.renal.failure",
        "LVEF",
        "left.ventricular.end.diastolic.diameter.LV",
        "respiratory.support",
        "oxygen.inhalation",
    ):
        assert by_col[held_fs_c]["final_eligibility_recommendation"] == HOLD_TIMING_VERIFICATION
        assert by_col[held_fs_c]["publication_timing_window"] == "IN_HOSPITAL_UNSPECIFIED"
        assert by_col[held_fs_c]["feature_set_assignment"] == "FS_C_CONDITIONAL_SENSITIVITY_HELD"

    # visit.times, duplicate copies, and undocumented columns barred from all FS
    assert by_col["visit.times"]["final_eligibility_recommendation"] == HOLD_TIMING_VERIFICATION
    assert by_col["visit.times"]["feature_set_assignment"] == "HELD_EXCLUDED_FROM_ALL_FS"
    assert by_col["LVEF.duplicate.copy"]["final_eligibility_recommendation"] == HOLD_CLINICAL_VERIFICATION
    assert by_col["undocumented.mystery.field"]["final_eligibility_recommendation"] == HOLD_CLINICAL_VERIFICATION

    # Hard exclusions
    assert by_col["Unnamed: 0"]["final_eligibility_recommendation"] == EXCLUDED_STRUCTURAL_INDEX
    assert by_col["inpatient.number"]["final_eligibility_recommendation"] == EXCLUDED_IDENTIFIER
    assert by_col["DestinationDischarge"]["final_eligibility_recommendation"] == EXCLUDED_OUTCOME_PROXY
    assert by_col["dischargeDay"]["final_eligibility_recommendation"] == EXCLUDED_TEMPORAL_LEAKAGE
    assert by_col["discharge.department"]["final_eligibility_recommendation"] == EXCLUDED_TEMPORAL_LEAKAGE
    assert by_col["re.admission.within.28.days"]["final_eligibility_recommendation"] == EXCLUDED_OUTCOME


def test_explicit_dictionary_discharge_timing_overrides_publication_evidence(tmp_path: Path) -> None:
    """Explicit dictionary discharge timing must override publication evidence or name heuristics."""
    data_dir = tmp_path / "override_in"
    data_dir.mkdir(parents=True)
    (data_dir / "dat.csv").write_text(
        "inpatient.number,heart.rate,re.admission.within.28.days\n"
        "P1,82,0\n"
        "P2,90,1\n",
        encoding="utf-8",
    )
    (data_dir / "dataDictionary.csv").write_text(
        "Variable,Definition,Timing\n"
        "inpatient.number,The patient unique ID,\n"
        "heart.rate,Heart rate recorded at hospital discharge,At discharge\n"
        "re.admission.within.28.days,Re-admission within 28 days,Post-discharge\n",
        encoding="utf-8",
    )
    cfg = Phase03Config(
        project_title="Heart Failure Readmission Prediction",
        phase="Evidence Hierarchy Override Test",
        data_dir=data_dir,
        output_dir=tmp_path / "out",
        governance=Phase03GovernanceConfig(data_mode="synthetic", fail_closed_isolation=False),
        endpoint=EndpointConfig(),
        cohort_rules=CohortRuleConfig(),
        figures=FigureConfig(generate_figures=False),
    )
    res = run_phase_03_pipeline(cfg)
    by_col = {r["original_column_name"]: r for r in res["payload"]["inventory_dicts"]}
    assert by_col["heart.rate"]["final_eligibility_recommendation"] == EXCLUDED_TEMPORAL_LEAKAGE
    assert "heart.rate" not in res["payload"]["feature_sets"]["FS_A"]["allowlist_columns"]
    assert "heart.rate" not in res["payload"]["feature_sets"]["FS_B"]["allowlist_columns"]


def test_strict_leakage_firewall_and_approval_enforcement(tmp_path: Path) -> None:
    """Firewall blocks prohibited/unverified columns and rejects unapproved feature-set artifacts."""
    res = _run_synth(tmp_path)
    payload = res["payload"]
    fw = payload["leakage_firewall"]

    assert fw["firewall_status"] == "PASS_ZERO_PROHIBITED_COLUMNS_ADMITTED"
    assert fw["all_mandatory_prohibited_blocked"] is True
    assert fw["approval_gate_enforced"] is True

    fs_a_spec = payload["feature_sets"]["FS_A"]
    fs_b_spec = payload["feature_sets"]["FS_B"]
    fs_a = fs_a_spec["allowlist_columns"]
    fs_b = fs_b_spec["allowlist_columns"]

    for forbidden in MANDATORY_PROHIBITED_COLUMNS + EXPLICITLY_INVESTIGATED_NON_ADMISSION_COLUMNS:
        assert forbidden not in fs_a
        assert forbidden not in fs_b
    for held_or_excluded in (
        "Unnamed: 0",
        "follow.up.status",
        "admission.date",
        "LVEF",
        "acute.renal.failure",
        "oxygen.inhalation",
        "undocumented.mystery.field",
    ):
        assert held_or_excluded not in fs_a
        assert held_or_excluded not in fs_b

    from cohort_definition.feature_eligibility import ClinicalFeatureInventoryRecord

    inv_lookup = {
        r["original_column_name"]: ClinicalFeatureInventoryRecord(**r)
        for r in payload["inventory_dicts"]
    }

    # Unapproved candidate feature set must be rejected when require_scientific_approval=True
    with pytest.raises(LeakageFirewallError):
        enforce_approved_modeling_feature_set(
            fs_b,
            fs_b_spec,
            inv_lookup,
            require_scientific_approval=True,
        )

    # Once explicitly approved, prohibited/held columns still trigger LeakageFirewallError
    approved_fs_b = dict(fs_b_spec)
    approved_fs_b["ready_for_actual_modeling"] = True
    approved_fs_b["scientific_approval_status"] = "APPROVED"
    assert enforce_approved_modeling_feature_set(fs_b, approved_fs_b, inv_lookup) == fs_b

    for bad_col in list(MANDATORY_PROHIBITED_COLUMNS) + [
        "DestinationDischarge",
        "dischargeDay",
        "visit.times",
        "LVEF",
        "acute.renal.failure",
        "oxygen.inhalation",
        "undocumented.mystery.field",
        "Unnamed: 0",
        "nonexistent_mystery_col",
    ]:
        with pytest.raises(LeakageFirewallError):
            enforce_predictor_allowlist(["age", bad_col], fs_b, inv_lookup)

    cohort_a = pd.read_csv(tmp_path / "out" / "cohorts" / "cohort_A_candidate.csv", dtype=str)
    ids_df, x_df, y_ser = extract_modeling_views(
        cohort_a,
        fs_b,
        inv_lookup,
        "inpatient.number",
        "re.admission.within.28.days",
        allowed_statuses={ELIGIBLE_CONFIRMED},
    )
    assert list(ids_df.columns) == ["inpatient.number"]
    assert list(x_df.columns) == fs_b
    assert y_ser.name == "re.admission.within.28.days"
