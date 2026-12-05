"""Tests for Stage E competing mortality, 7-criterion feasibility, and cross-horizon checks."""

from __future__ import annotations

from pathlib import Path

from cohort_definition.config import (
    CohortRuleConfig,
    EndpointConfig,
    FigureConfig,
    Phase03Config,
    Phase03GovernanceConfig,
    load_phase_03_config,
)
from cohort_definition.pipeline import run_phase_03_pipeline


def test_competing_mortality_7_criterion_feasibility_and_ordering(tmp_path: Path) -> None:
    """Verify 7-criterion competing-risk feasibility refuses unsupported survival modeling claims."""
    project_root = Path(__file__).resolve().parent.parent.parent
    cfg = load_phase_03_config(
        project_root / "configs" / "phase_03_synthetic.yaml",
        overrides={"output_dir": str(tmp_path / "out"), "generate_figures": False},
    )
    res = run_phase_03_pipeline(cfg)
    comp = res["payload"]["competing_outcomes"]

    ordering = comp["event_ordering_counts_cohort_A"]
    assert ordering["in_hospital_mortality_prior_to_discharge"] == 5
    assert ordering["post_discharge_death_within_28d_without_readmission"] == 2
    assert ordering["death_within_28d_after_recorded_readmission"] == 1
    assert ordering["death_within_28d_with_readmission_unknown_ordering"] == 1
    assert ordering["death_outside_28d_primary_horizon"] == 4

    feas = comp["competing_risk_survival_feasibility"]
    assert feas["has_death_time_column"] is True
    assert feas["has_readmission_time_column"] is True
    assert feas["criterion_1_endpoint_time_origin_verified"] is False
    assert feas["criterion_2_event_ordering_verified"] is False
    assert feas["criterion_3_follow_up_completeness_verified"] is False
    assert feas["criterion_4_last_known_follow_up_time_column_present"] is False
    assert feas["criterion_5_administrative_censoring_verified"] is False
    assert feas["criterion_6_r28_positive_missing_event_time_count"] >= 1
    assert feas["criterion_7_r28_negative_without_time_count_ambiguous_vs_no_event"] >= 1
    assert feas["formal_fine_gray_or_csh_feasible_without_censoring_assumptions"] is False
    assert feas["feasibility_verdict"] == "NOT_ESTABLISHED_INSUFFICIENT_CENSORING_AND_FOLLOW_UP_EVIDENCE"
    assert comp["cross_horizon_total_contradictions"] >= 1


def test_competing_mortality_contradiction_detected_when_death_precedes_readmission(tmp_path: Path) -> None:
    """Verify t_death < t_readm contradiction and missing censoring prevent survival feasibility."""
    data_dir = tmp_path / "contradict_in"
    data_dir.mkdir(parents=True)
    (data_dir / "dat.csv").write_text(
        "inpatient.number,age,outcome.during.hospitalization,re.admission.within.28.days,"
        "death.within.28.days,time.of.death..days.from.admission.,re.admission.time..days.from.admission.\n"
        "P1,70,Alive,1,1,5,15\n"
        "P2,65,Alive,0,0,,\n",
        encoding="utf-8",
    )
    (data_dir / "dataDictionary.csv").write_text(
        "Variable,Definition,Timing\n"
        "inpatient.number,The patient unique ID,\n"
        "age,Patient age,\n"
        "outcome.during.hospitalization,Vital status during hospitalization,During stay\n"
        "re.admission.within.28.days,Re-admission within 28 days,Post-discharge\n"
        "death.within.28.days,Death within 28 days,Post-discharge\n"
        "time.of.death..days.from.admission.,Days from admission to death,Post-discharge\n"
        "re.admission.time..days.from.admission.,Days from admission to readmission,Post-discharge\n",
        encoding="utf-8",
    )
    cfg = Phase03Config(
        project_title="Heart Failure Readmission Prediction",
        phase="Competing Mortality Test",
        data_dir=data_dir,
        output_dir=tmp_path / "out",
        governance=Phase03GovernanceConfig(data_mode="synthetic", fail_closed_isolation=False),
        endpoint=EndpointConfig(),
        cohort_rules=CohortRuleConfig(),
        figures=FigureConfig(generate_figures=False),
    )
    res = run_phase_03_pipeline(cfg)
    comp = res["payload"]["competing_outcomes"]
    assert comp["event_ordering_counts_cohort_A"]["death_within_28d_before_readmission_contradiction"] == 1
    assert comp["competing_risk_survival_feasibility"]["formal_fine_gray_or_csh_feasible_without_censoring_assumptions"] is False
