"""Tests for Stage B endpoint/prediction-setting adjudication and Stages C/D cohort rules."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from cohort_definition.config import load_phase_03_config
from cohort_definition.pipeline import run_phase_03_pipeline


def _synthetic_config(tmp_path: Path):
    project_root = Path(__file__).resolve().parent.parent.parent
    return load_phase_03_config(
        project_root / "configs" / "phase_03_synthetic.yaml",
        overrides={"output_dir": str(tmp_path / "phase03_out"), "generate_figures": False},
    )


def test_endpoint_adjudication_separates_4_concepts_and_early_events(tmp_path: Path) -> None:
    """Primary endpoint preserves 28-day label, separates 4 concepts, and audits Day 0/1 overlap."""
    res = run_phase_03_pipeline(_synthetic_config(tmp_path))
    payload = res["payload"]
    ep = payload["endpoint_specification"]
    early = payload["early_event_window_audit"]

    assert ep["target_variable"] == "re.admission.within.28.days"
    assert ep["observation_horizon"].startswith("28 days")
    assert "strictly distinct from 30-day readmission" in ep["observation_horizon"]
    assert "Admission-Day Baseline Assessment Prediction" in ep["prediction_setting_name"]
    assert "NOT claimed" in ep["deployment_readiness_disclaimer"]
    assert len(payload["endpoint_concepts"]) == 4
    assert len(payload["endpoint_hypotheses"]) == 3

    assert early["precise_intraday_landmark_verifiable"] is False
    assert early["study_paradigm_classification"] == "RETROSPECTIVE_BASELINE_PROGNOSTIC_MODELING"
    assert early["real_time_deployment_ready_claimed"] is False
    assert early["cohort_A_early_events"]["discharge_day_0_count"] >= 1
    assert early["cohort_A_early_events"]["discharge_day_le_1_count"] >= 2
    assert early["cohort_A_early_events"]["death_time_le_1_day_count"] >= 1
    assert early["cohort_A_early_events"]["readmission_time_le_1_day_count"] >= 1


def test_cohort_exclusion_rules_ordering_and_reconciled_counts(tmp_path: Path) -> None:
    """Verify EX-01..EX-10B sequential ordering, zero double-counting, and reconciled disposition counts."""
    res = run_phase_03_pipeline(_synthetic_config(tmp_path))
    payload = res["payload"]
    ex_log = payload["exclusion_log"]
    comps = {c["cohort_key"]: c for c in payload["cohort_comparison"]}
    integrity = res["integrity_verification"]

    assert integrity["overall_integrity_passed"] is True
    assert [r["execution_order"] for r in ex_log] == list(range(1, 13))
    expected_ids = [
        "EX-01",
        "EX-02",
        "EX-03",
        "EX-04",
        "EX-05",
        "EX-06",
        "EX-07",
        "EX-08A",
        "EX-08B",
        "EX-09",
        "EX-10A",
        "EX-10B",
    ]
    assert [r["rule_id"] for r in ex_log] == expected_ids

    by_id = {r["rule_id"]: r for r in ex_log}
    assert by_id["EX-01"]["n_excluded"] == 1
    assert by_id["EX-02"]["n_excluded"] == 2
    assert by_id["EX-03"]["n_excluded"] == 1
    assert by_id["EX-04"]["n_excluded"] == 2
    assert by_id["EX-05"]["n_excluded"] == 1
    assert by_id["EX-06"]["n_excluded"] == 3
    assert by_id["EX-07"]["n_excluded"] == 1

    # Cohort A retains 139 patients including all 5 reconciled deaths (3 concordant + 2 discordant)
    assert comps["cohort_A"]["n_records"] == 139
    assert comps["cohort_A"]["in_hospital_death_count"] == 5
    assert comps["cohort_A"]["dama_count"] == 3
    assert comps["cohort_A"]["documented_transfer_count"] == 3
    assert comps["cohort_A"]["unknown_or_other_disposition_count"] == 3

    # Cohort B excludes 4 outcome==Dead (EX-08A) + 1 discordant Destination==Died (EX-08B)
    assert by_id["EX-08A"]["n_excluded"] == 4
    assert by_id["EX-08B"]["n_excluded"] == 1
    assert comps["cohort_B"]["n_records"] == 134
    assert comps["cohort_B"]["in_hospital_death_count"] == 0

    # Cohort C separates DAMA (EX-09=3), HealthcareFacility transfers (EX-10A=3), and Unknown/Other (EX-10B=3)
    assert by_id["EX-09"]["n_excluded"] == 3
    assert by_id["EX-10A"]["n_excluded"] == 3
    assert by_id["EX-10B"]["n_excluded"] == 3
    assert comps["cohort_C"]["n_records"] == 125
    assert comps["cohort_C"]["dama_count"] == 0
    assert comps["cohort_C"]["documented_transfer_count"] == 0
    assert comps["cohort_C"]["unknown_or_other_disposition_count"] == 0


def test_original_target_labels_and_raw_features_preserved_unmodified(tmp_path: Path) -> None:
    """Cohort CSVs must preserve raw original target labels and patient IDs without alteration."""
    cfg = _synthetic_config(tmp_path)
    run_phase_03_pipeline(cfg)

    src_df = pd.read_csv(cfg.data_dir / "dat.csv", dtype=str)
    cohort_a = pd.read_csv(cfg.output_dir / "cohorts" / "cohort_A_candidate.csv", dtype=str)

    assert not cohort_a["inpatient.number"].duplicated().any()
    assert set(cohort_a["re.admission.within.28.days"]).issubset({"0", "1"})
    assert "SYNTH-CONF-001" not in set(cohort_a["inpatient.number"])
    assert "SYNTH-P3-1010" in set(cohort_a["inpatient.number"])
    assert "SYNTH-P3-1020" in set(cohort_a["inpatient.number"])

    src_row20 = src_df.loc[src_df["inpatient.number"] == "SYNTH-P3-1020", "re.admission.within.28.days"].iloc[0]
    ca_row20 = cohort_a.loc[cohort_a["inpatient.number"] == "SYNTH-P3-1020", "re.admission.within.28.days"].iloc[0]
    assert src_row20 == ca_row20 == "0"
    assert cohort_a["lactate"].isna().all()
