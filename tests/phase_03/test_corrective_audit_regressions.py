"""Comprehensive regression tests verifying all 10 corrective audit requirements."""

from __future__ import annotations

from pathlib import Path

import pytest

from cohort_definition.config import (
    CohortRuleConfig,
    EndpointConfig,
    FigureConfig,
    Phase03Config,
    Phase03GovernanceConfig,
    load_phase_03_config,
)
from cohort_definition.disposition_reconciliation import (
    RECON_ALIVE_OTHER_DEST,
    RECON_ALIVE_UNKNOWN_DEST,
    RECON_DEATH_CONCORDANT,
    RECON_DEATH_DESTINATION_ONLY,
    RECON_DEATH_OUTCOME_ONLY,
    RECON_FACILITY_TRANSFER,
    reconcile_single_disposition,
)
from cohort_definition.feature_eligibility import (
    ELIGIBLE_CONDITIONAL,
    ELIGIBLE_CONFIRMED,
    HOLD_CLINICAL_VERIFICATION,
    HOLD_TIMING_VERIFICATION,
)
from cohort_definition.leakage_firewall import (
    LeakageFirewallError,
    enforce_approved_modeling_feature_set,
)
from cohort_definition.pipeline import run_phase_03_pipeline
from cohort_definition.publication_evidence import (
    TIMING_WINDOWS_8,
    lookup_publication_evidence,
)


def test_publication_timing_evidence_exact_matching_and_windows() -> None:
    """Verify exact variable-level matching across all 8 windows without name-guessing."""
    age_ev = lookup_publication_evidence("age")
    assert age_ev is not None
    assert age_ev.documented_measurement_window == "PRE_ADMISSION_HISTORY"
    assert "front sheet" in age_ev.supporting_timing_statement.lower()

    bmi_ev = lookup_publication_evidence("BMI")
    assert bmi_ev is not None
    assert bmi_ev.documented_measurement_window == "ADMISSION_DAY_MEASUREMENT"
    assert "hour-zero" in bmi_ev.earliest_justified_availability.lower()

    bnp_ev = lookup_publication_evidence("BNP")
    assert bnp_ev is not None
    assert bnp_ev.documented_measurement_window == "DAY_ONE_LABORATORY"
    assert "hour-zero" in bnp_ev.earliest_justified_availability.lower()

    arf_ev = lookup_publication_evidence("acute.renal.failure")
    assert arf_ev is not None
    assert arf_ev.documented_measurement_window == "IN_HOSPITAL_UNSPECIFIED"
    assert arf_ev.eligibility_decision == HOLD_TIMING_VERIFICATION

    visit_ev = lookup_publication_evidence("visit.times")
    assert visit_ev is not None
    assert visit_ev.documented_measurement_window == "UNRESOLVED_TIMING"
    assert visit_ev.eligibility_decision == HOLD_TIMING_VERIFICATION

    # Unlisted variable name that merely sounds like a lab must NOT match publication registry!
    assert lookup_publication_evidence("unlisted.custom.sodium.test") is None
    assert len(TIMING_WINDOWS_8) == 8


def test_unlisted_dictionary_variable_is_conditional_and_rejected_by_primary_firewall(
    tmp_path: Path,
) -> None:
    """Conditional features absent from publication registry cannot auto-enter approved primary matrix."""
    data_dir = tmp_path / "cond_in"
    data_dir.mkdir(parents=True)
    (data_dir / "dat.csv").write_text(
        "inpatient.number,age,custom.serum.biomarker,re.admission.within.28.days\n"
        "P1,72,4.5,0\n"
        "P2,68,5.1,1\n",
        encoding="utf-8",
    )
    (data_dir / "dataDictionary.csv").write_text(
        "Variable,Definition,Timing\n"
        "inpatient.number,The patient unique ID,\n"
        "age,Patient age,\n"
        "custom.serum.biomarker,Custom serum potassium assay,\n"
        "re.admission.within.28.days,Re-admission within 28 days,Post-discharge\n",
        encoding="utf-8",
    )
    cfg = Phase03Config(
        project_title="Heart Failure Readmission Prediction",
        phase="Conditional Feature Test",
        data_dir=data_dir,
        output_dir=tmp_path / "out",
        governance=Phase03GovernanceConfig(data_mode="synthetic", fail_closed_isolation=False),
        endpoint=EndpointConfig(),
        cohort_rules=CohortRuleConfig(),
        figures=FigureConfig(generate_figures=False),
    )
    res = run_phase_03_pipeline(cfg)
    payload = res["payload"]
    by_col = {r["original_column_name"]: r for r in payload["inventory_dicts"]}

    assert by_col["age"]["final_eligibility_recommendation"] == ELIGIBLE_CONFIRMED
    assert by_col["custom.serum.biomarker"]["final_eligibility_recommendation"] == ELIGIBLE_CONDITIONAL
    assert "custom.serum.biomarker" not in payload["feature_sets"]["FS_A"]["allowlist_columns"]
    assert "custom.serum.biomarker" not in payload["feature_sets"]["FS_B"]["allowlist_columns"]

    from cohort_definition.feature_eligibility import ClinicalFeatureInventoryRecord

    inv_lookup = {
        r["original_column_name"]: ClinicalFeatureInventoryRecord(**r)
        for r in payload["inventory_dicts"]
    }
    approved_fs_b = {
        "feature_set_id": "FS-B",
        "ready_for_actual_modeling": True,
        "scientific_approval_status": "APPROVED",
        "allowlist_columns": ["age", "custom.serum.biomarker"],
    }
    with pytest.raises(LeakageFirewallError):
        enforce_approved_modeling_feature_set(
            ["age", "custom.serum.biomarker"],
            approved_fs_b,
            inv_lookup,
            allow_conditional_features=False,
        )


def test_disposition_reconciliation_and_unknown_vs_transfer_separation(tmp_path: Path) -> None:
    """Verify mortality source disagreements and keep Unknown/Other separate from HealthcareFacility."""
    tokens = {"unknown", "unk", "na", "n/a", "null", "none", "missing"}

    assert reconcile_single_disposition("Dead", "Died", tokens)["reconciled_state"] == RECON_DEATH_CONCORDANT
    assert reconcile_single_disposition("Dead", "Unknown", tokens)["reconciled_state"] == RECON_DEATH_OUTCOME_ONLY
    assert reconcile_single_disposition("Alive", "Died", tokens)["reconciled_state"] == RECON_DEATH_DESTINATION_ONLY
    assert reconcile_single_disposition("Alive", "HealthcareFacility", tokens)["reconciled_state"] == RECON_FACILITY_TRANSFER
    assert reconcile_single_disposition("Alive", "Unknown", tokens)["reconciled_state"] == RECON_ALIVE_UNKNOWN_DEST
    assert reconcile_single_disposition("Alive", "OtherCustomDest", tokens)["reconciled_state"] == RECON_ALIVE_OTHER_DEST

    project_root = Path(__file__).resolve().parent.parent.parent
    cfg = load_phase_03_config(
        project_root / "configs" / "phase_03_synthetic.yaml",
        overrides={"output_dir": str(tmp_path / "out"), "generate_figures": False},
    )
    res = run_phase_03_pipeline(cfg)
    mort_rec = res["payload"]["disposition_reconciliation"]["cohort_A"]["mortality_reconciliation"]
    assert mort_rec["death_count_outcome_column_only_phase02"] == 4
    assert mort_rec["death_count_destination_column_only"] == 4
    assert mort_rec["death_count_concordant_both_columns"] == 3
    assert mort_rec["death_count_discordant_outcome_only"] == 1
    assert mort_rec["death_count_discordant_destination_only"] == 1
    assert mort_rec["death_count_union_either_source"] == 5


def test_phase_02_discharge_diagnostic_does_not_leak_into_step_03_logs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Phase 03 console output must reflect Admission-Day Baseline Assessment, never Phase 02 discharge phrasing."""
    project_root = Path(__file__).resolve().parent.parent.parent
    cfg = load_phase_03_config(
        project_root / "configs" / "phase_03_synthetic.yaml",
        overrides={"output_dir": str(tmp_path / "out"), "generate_figures": False},
    )
    run_phase_03_pipeline(cfg)
    captured = capsys.readouterr()
    assert "relative to discharge prediction time" not in captured.out
    assert "Admission-Day Baseline Assessment Prediction" in captured.out
    assert "Phase 02 preliminary discharge-time audit captured for traceability only" in captured.out
