"""Tests for patient-level stratified splitting, fold integrity, sensitivity inheritance, and holdout sealing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cohort_definition.approval import finalize_scientific_approval_and_freeze, prepare_scientific_approval_package
from cohort_definition.config import Phase03GovernanceConfig, load_phase_03_config
from cohort_definition.pipeline import run_phase_03_pipeline
from preprocessing.config import Phase04Config, ValidationDesignConfig
from preprocessing.fold_registry import build_fold_registry
from preprocessing.pipeline import run_phase_04_pipeline
from preprocessing.splitting import (
    HoldoutAccessViolationError,
    create_patient_level_splits,
    load_sealed_holdout_dataset,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SYNTH_DATA = PROJECT_ROOT / "tests" / "fixtures" / "phase_03_synthetic"


def _synthetic_governance() -> Phase03GovernanceConfig:
    return Phase03GovernanceConfig(
        data_mode="synthetic",
        quiet_console=True,
        allow_raw_value_logging=False,
        require_input_immutability_check=True,
        fail_closed_isolation=False,
        reject_cloud_sync_paths=False,
        allow_workspace_override=True,
    )


def _run_to_phase04(tmp_path: Path) -> tuple[Path, dict]:
    p3_dir = tmp_path / "phase03"
    wp01_dir = tmp_path / "wp01"
    gov = _synthetic_governance()
    run_phase_03_pipeline(
        load_phase_03_config(
            PROJECT_ROOT / "configs" / "phase_03_synthetic.yaml",
            overrides={"output_dir": str(p3_dir), "generate_figures": False},
        )
    )
    prepare_scientific_approval_package(
        data_dir=SYNTH_DATA, phase03_dir=p3_dir, output_dir=wp01_dir, governance=gov, project_root=PROJECT_ROOT
    )
    finalize_scientific_approval_and_freeze(
        data_dir=SYNTH_DATA,
        phase03_dir=p3_dir,
        output_dir=wp01_dir,
        governance=gov,
        project_root=PROJECT_ROOT,
        synthetic_test_approval=True,
    )
    from preprocessing.config import load_phase_04_config

    p4_cfg = load_phase_04_config(
        PROJECT_ROOT / "configs" / "phase_04_synthetic.yaml",
        overrides={"output_dir": str(wp01_dir), "wp01_dir": str(wp01_dir)},
    )
    res = run_phase_04_pipeline(p4_cfg)
    return wp01_dir, res


def test_patient_level_split_reproducible_stratified_and_zero_overlap(tmp_path: Path) -> None:
    wp01_1, _ = _run_to_phase04(tmp_path / "run1")
    wp01_2, _ = _run_to_phase04(tmp_path / "run2")

    dev1 = pd.read_csv(wp01_1 / "phase_04" / "splits" / "development" / "cohort_A_development.csv", dtype=str)
    dev2 = pd.read_csv(wp01_2 / "phase_04" / "splits" / "development" / "cohort_A_development.csv", dtype=str)
    hold1 = pd.read_csv(wp01_1 / "phase_04" / "splits" / "holdout_sealed" / "cohort_A_holdout.csv", dtype=str)

    assert dev1["inpatient.number"].tolist() == dev2["inpatient.number"].tolist()
    assert set(dev1["inpatient.number"]).isdisjoint(set(hold1["inpatient.number"]))

    # Raw target preservation against frozen cohort
    frozen_a = pd.read_csv(wp01_1 / "frozen" / "cohorts" / "cohort_A_frozen.csv", dtype=str)
    combined = pd.concat([dev1, hold1], ignore_index=True)
    assert len(combined) == len(frozen_a)
    frozen_map = dict(zip(frozen_a["inpatient.number"], frozen_a["re.admission.within.28.days"]))
    for pid, tgt in zip(combined["inpatient.number"], combined["re.admission.within.28.days"]):
        assert frozen_map[pid] == tgt


def test_outer_repeated_and_nested_fold_integrity_and_inheritance(tmp_path: Path) -> None:
    wp01_dir, _ = _run_to_phase04(tmp_path)
    p4_dir = wp01_dir / "phase_04"
    reg = json.loads((p4_dir / "fold_registry.json").read_text(encoding="utf-8"))
    sm = json.loads((p4_dir / "split_manifest.json").read_text(encoding="utf-8"))

    assert len(reg["primary_outer_cv"]) == 5
    assert len(reg["repeated_outer_cv"]) == 5

    for f in reg["primary_outer_cv"]:
        tr_set = set(f["train_patient_ids"])
        va_set = set(f["val_patient_ids"])
        assert tr_set.isdisjoint(va_set)
        assert f["train_positive_count"] > 0 and f["val_positive_count"] > 0

        for inf in reg["nested_inner_cv"][f"outer_fold_{f['fold_id']}"]:
            itr = set(inf["train_patient_ids"])
            iva = set(inf["val_patient_ids"])
            assert itr.isdisjoint(iva)
            assert (itr | iva).isdisjoint(va_set)

    # Sensitivity cohort inheritance verification
    dev_a_pids = set(
        pd.read_csv(p4_dir / "splits" / "development" / "cohort_A_development.csv", dtype=str)["inpatient.number"]
    )
    hold_a_pids = set(
        pd.read_csv(p4_dir / "splits" / "holdout_sealed" / "cohort_A_holdout.csv", dtype=str)["inpatient.number"]
    )
    for sk in ("cohort_B", "cohort_C", "cohort_A_early_event_sensitivity"):
        s_dev = set(pd.read_csv(p4_dir / "splits" / "development" / f"{sk}_development.csv", dtype=str)["inpatient.number"])
        s_hold = set(pd.read_csv(p4_dir / "splits" / "holdout_sealed" / f"{sk}_holdout.csv", dtype=str)["inpatient.number"])
        assert s_dev.issubset(dev_a_pids)
        assert s_hold.issubset(hold_a_pids)
        assert s_dev.isdisjoint(s_hold)

    # Holdout gate & zero holdout feature stats check
    assert sm["holdout_sealed"] is True
    assert sm["holdout_feature_statistics_exposed"] is False
    with pytest.raises(HoldoutAccessViolationError):
        load_sealed_holdout_dataset(p4_dir, "cohort_A", authorize_final_holdout_evaluation=False)


def test_clustered_patient_rows_never_cross_folds(tmp_path: Path) -> None:
    """Verify StratifiedGroupKFold keeps repeated encounters of the same patient in one fold."""
    rows = []
    for p_idx in range(30):
        pid = f"PAT-{p_idx}"
        y = "1" if p_idx < 10 else "0"
        for _ in range(2):
            rows.append({"inpatient.number": pid, "re.admission.within.28.days": y, "age": "65"})
    df = pd.DataFrame(rows)
    cfg = Phase04Config(
        project_title="Test",
        phase="Test",
        data_dir=tmp_path,
        output_dir=tmp_path,
        wp01_dir=tmp_path,
        validation=ValidationDesignConfig(random_seed=42, outer_cv_folds=5, repeated_cv_repeats=2, nested_inner_cv_folds=3),
    )
    reg, _ = build_fold_registry(df, {}, cfg, tmp_path)
    for f in reg["primary_outer_cv"]:
        assert set(f["train_patient_ids"]).isdisjoint(set(f["val_patient_ids"]))
