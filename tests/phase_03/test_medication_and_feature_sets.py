"""Tests for Stage I medication strategy, Stage J revised FS-A/B/C/M, and Stage K policies."""

from __future__ import annotations

from pathlib import Path

from cohort_definition.config import load_phase_03_config
from cohort_definition.pipeline import run_phase_03_pipeline


def test_medication_1_to_n_protection_and_fs_m_deferral(tmp_path: Path) -> None:
    """dat_md.csv 1:N multiplicity must be detected, never joined 1:N, and FS-M separately deferred."""
    project_root = Path(__file__).resolve().parent.parent.parent
    cfg = load_phase_03_config(
        project_root / "configs" / "phase_03_synthetic.yaml",
        overrides={"output_dir": str(tmp_path / "out"), "generate_figures": False},
    )
    res = run_phase_03_pipeline(cfg)
    payload = res["payload"]
    med = payload["medication_strategy"]
    fs = payload["feature_sets"]

    assert med["medication_table_present"] is True
    assert med["pre_prediction_timing_verified"] is False
    assert med["eligible_for_primary_admission_model"] is False
    assert med["table_summaries"][0]["observed_cardinality"] == "1:N"
    assert med["table_summaries"][0]["max_rows_per_patient"] >= 2

    comp_a = next(c for c in payload["cohort_comparison"] if c["cohort_key"] == "cohort_A")
    assert comp_a["n_records"] == comp_a["n_unique_patients"] == 139

    assert fs["FS_M"]["available_for_modeling"] is False
    assert fs["FS_M"]["ready_for_actual_modeling"] is False
    assert fs["FS_M"]["medication_predictor_count"] == 0


def test_revised_feature_sets_and_stage_k_redundancy_groups(tmp_path: Path) -> None:
    """Verify FS-A <= FS-B, FS-C sensitivity separation, approval flags, and Stage K policies."""
    project_root = Path(__file__).resolve().parent.parent.parent
    cfg = load_phase_03_config(
        project_root / "configs" / "phase_03_synthetic.yaml",
        overrides={"output_dir": str(tmp_path / "out"), "generate_figures": False},
    )
    res = run_phase_03_pipeline(cfg)
    fs = res["payload"]["feature_sets"]
    policy = fs["stage_k_policy"]

    fs_a_cols = set(fs["FS_A"]["allowlist_columns"])
    fs_b_cols = set(fs["FS_B"]["allowlist_columns"])
    assert fs_a_cols.issubset(fs_b_cols)
    assert len(fs_b_cols) > len(fs_a_cols)

    # All candidate feature sets remain pending approval and unready for actual modeling
    for key in ("FS_A", "FS_B", "FS_C", "FS_M"):
        assert fs[key]["ready_for_actual_modeling"] is False
        assert fs[key]["available_for_modeling"] is False

    # Demographics and admission-note comorbidities belong to FS-A & FS-B
    assert {"age", "ageCat", "gender", "diabetes", "hypertension"}.issubset(fs_a_cols)
    # Admission-day vitals and day-one labs belong to FS-B (not FS-A minimal baseline)
    assert {"BMI", "systolic.blood.pressure", "creatinine.enzymatic.method", "BNP", "lactate"}.issubset(fs_b_cols)
    assert "BNP" not in fs_a_cols
    assert "lactate" not in fs_a_cols

    # FS-C holds acute complications, echo, and respiratory/oxygen interventions separately
    fs_c_held = {c["column_name"] for c in fs["FS_C"]["conditional_held_candidates"]}
    assert {
        "acute.renal.failure",
        "LVEF",
        "left.ventricular.end.diastolic.diameter.LV",
        "respiratory.support",
        "oxygen.inhalation",
    }.issubset(fs_c_held)
    assert "visit.times" in fs["FS_C"]["strictly_excluded_from_fs_c"]

    # Stage K keeps 100%-missing and constant admissible columns without full-cohort pruning
    assert "lactate" in policy["completely_missing_admissible_columns"]
    assert "hypertension" in policy["constant_admissible_columns"]

    group_ids = {g["group_id"] for g in policy["derived_and_related_redundancy_groups"]}
    assert "ANTHROPOMETRIC_BMI_GROUP" in group_ids
    assert "HEMODYNAMIC_BP_MAP_GROUP" in group_ids
    assert "NEURO_GCS_COMPONENT_GROUP" in group_ids
    assert "COMORBIDITY_CHARLSON_GROUP" in group_ids
    assert "RENAL_FILTRATION_GROUP" in group_ids
