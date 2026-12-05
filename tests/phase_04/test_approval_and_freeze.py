"""Tests for Phase 03 finalization, scientific approval gate, targeted review, early-event sensitivity, and immutable freeze."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from cohort_definition.approval import (
    RESEARCH_DECISION_SPECS,
    classify_targeted_review_risk,
    finalize_scientific_approval_and_freeze,
    prepare_scientific_approval_package,
)
from cohort_definition.config import Phase03GovernanceConfig, load_phase_03_config
from cohort_definition.governance import RestrictedDataError
from cohort_definition.leakage_firewall import LeakageFirewallError, enforce_approved_modeling_feature_set
from cohort_definition.pipeline import run_phase_03_pipeline
from preprocessing.approval_gate import ApprovalGateError, verify_scientific_approval_and_freeze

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


def _setup_p3_and_pkg(tmp_path: Path) -> tuple[Path, Path]:
    p3_dir = tmp_path / "phase03"
    wp01_dir = tmp_path / "wp01"
    cfg = load_phase_03_config(
        PROJECT_ROOT / "configs" / "phase_03_synthetic.yaml",
        overrides={"output_dir": str(p3_dir), "generate_figures": False},
    )
    run_phase_03_pipeline(cfg)
    prepare_scientific_approval_package(
        data_dir=SYNTH_DATA,
        phase03_dir=p3_dir,
        output_dir=wp01_dir,
        governance=_synthetic_governance(),
        project_root=PROJECT_ROOT,
    )
    return p3_dir, wp01_dir


def test_unapproved_feature_set_and_missing_approval_rejected(tmp_path: Path) -> None:
    p3_dir, wp01_dir = _setup_p3_and_pkg(tmp_path)
    fs_b = json.loads((p3_dir / "feature_sets" / "FS_B_admission_day_clinical.json").read_text(encoding="utf-8"))
    with pytest.raises(LeakageFirewallError):
        enforce_approved_modeling_feature_set(
            fs_b["allowlist_columns"], fs_b, {}, require_scientific_approval=True
        )
    with pytest.raises(ApprovalGateError):
        verify_scientific_approval_and_freeze(wp01_dir, _synthetic_governance())


def test_approval_manifest_validation_and_restricted_synthetic_guard(tmp_path: Path) -> None:
    p3_dir, wp01_dir = _setup_p3_and_pkg(tmp_path)
    pkg = wp01_dir / "approval_package"
    reg = pd.read_csv(pkg / "clinical_feature_approval_register.csv", dtype=str, keep_default_na=False)
    reg_rows = reg.to_dict(orient="records")

    # 1. Placeholder reviewer rejected
    bad_json = pkg / "bad_reviewer.json"
    bad_json.write_text(
        json.dumps(
            {
                "reviewer_identity": "TBD",
                "approval_date": "2026-11-19",
                "research_decisions": [
                    {"decision_id": d.decision_id, "reviewer_decision": "APPROVED"}
                    for d in RESEARCH_DECISION_SPECS
                ],
                "feature_approvals": [
                    {"original_feature_name": r["original_feature_name"], "reviewer_approval": r["recommended_action"]}
                    for r in reg_rows
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="reviewer_identity"):
        finalize_scientific_approval_and_freeze(
            data_dir=SYNTH_DATA,
            phase03_dir=p3_dir,
            output_dir=wp01_dir,
            governance=_synthetic_governance(),
            project_root=PROJECT_ROOT,
            signed_submission_json=bad_json,
        )

    # 2. Approving a prohibited column raises LeakageFirewallError
    bad_feat_json = pkg / "bad_feat.json"
    bad_feat_json.write_text(
        json.dumps(
            {
                "reviewer_identity": "Dr. Clinical Lead",
                "approval_date": "2026-11-19",
                "research_decisions": [
                    {"decision_id": d.decision_id, "reviewer_decision": "APPROVED"}
                    for d in RESEARCH_DECISION_SPECS
                ],
                "feature_approvals": [
                    {
                        "original_feature_name": r["original_feature_name"],
                        "reviewer_approval": "APPROVE_FS_B_ONLY"
                        if r["original_feature_name"] == "dischargeDay"
                        else r["recommended_action"],
                    }
                    for r in reg_rows
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(LeakageFirewallError):
        finalize_scientific_approval_and_freeze(
            data_dir=SYNTH_DATA,
            phase03_dir=p3_dir,
            output_dir=wp01_dir,
            governance=_synthetic_governance(),
            project_root=PROJECT_ROOT,
            signed_submission_json=bad_feat_json,
        )

    # 3. synthetic_test_approval=True strictly rejected in restricted_local mode
    restricted_gov = Phase03GovernanceConfig(
        data_mode="restricted_local",
        fail_closed_isolation=False,
        reject_cloud_sync_paths=False,
        allow_workspace_override=True,
    )
    with pytest.raises(RestrictedDataError):
        finalize_scientific_approval_and_freeze(
            data_dir=SYNTH_DATA,
            phase03_dir=p3_dir,
            output_dir=wp01_dir,
            governance=restricted_gov,
            project_root=PROJECT_ROOT,
            synthetic_test_approval=True,
        )


def test_frozen_artifact_hash_verification_and_immutable_version_guard(tmp_path: Path) -> None:
    p3_dir, wp01_dir = _setup_p3_and_pkg(tmp_path)
    finalize_scientific_approval_and_freeze(
        data_dir=SYNTH_DATA,
        phase03_dir=p3_dir,
        output_dir=wp01_dir,
        governance=_synthetic_governance(),
        project_root=PROJECT_ROOT,
        synthetic_test_approval=True,
    )
    ver = verify_scientific_approval_and_freeze(wp01_dir, _synthetic_governance())
    assert ver["gate_passed"] is True

    # Idempotent re-freeze with same protocol version & same features succeeds
    finalize_scientific_approval_and_freeze(
        data_dir=SYNTH_DATA,
        phase03_dir=p3_dir,
        output_dir=wp01_dir,
        governance=_synthetic_governance(),
        project_root=PROJECT_ROOT,
        synthetic_test_approval=True,
    )

    # Different approved feature subset under SAME version raises FileExistsError
    pkg = wp01_dir / "approval_package"
    reg = pd.read_csv(pkg / "clinical_feature_approval_register.csv", dtype=str, keep_default_na=False)
    changed_json = pkg / "changed_signed.json"
    changed_json.write_text(
        json.dumps(
            {
                "reviewer_identity": "Dr. Clinical Lead",
                "approval_date": "2026-11-19",
                "protocol_version": "v1.0",
                "research_decisions": [
                    {"decision_id": d.decision_id, "reviewer_decision": "APPROVED"}
                    for d in RESEARCH_DECISION_SPECS
                ],
                "feature_approvals": [
                    {
                        "original_feature_name": r["original_feature_name"],
                        "reviewer_approval": "REJECT"
                        if r["original_feature_name"] == "sodium"
                        else r["recommended_action"],
                    }
                    for r in reg.to_dict(orient="records")
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileExistsError, match="IMMUTABLE FREEZE PROTECTION"):
        finalize_scientific_approval_and_freeze(
            data_dir=SYNTH_DATA,
            phase03_dir=p3_dir,
            output_dir=wp01_dir,
            governance=_synthetic_governance(),
            project_root=PROJECT_ROOT,
            signed_submission_json=changed_json,
        )

    # Tampering frozen cohort triggers hash mismatch inside approval gate
    cohort_a_path = wp01_dir / "frozen" / "cohorts" / "cohort_A_frozen.csv"
    orig_bytes = cohort_a_path.read_bytes()
    cohort_a_path.write_bytes(orig_bytes + b" ")
    with pytest.raises(ApprovalGateError, match="HASH MISMATCH"):
        verify_scientific_approval_and_freeze(wp01_dir, _synthetic_governance())


def test_targeted_clinical_risk_holds_fio2_and_early_event_cohort(tmp_path: Path) -> None:
    risk_fio2, action_fio2, _ = classify_targeted_review_risk(
        {
            "original_column_name": "fio2",
            "final_eligibility_recommendation": "ELIGIBLE_CONFIRMED",
            "feature_set_assignment": "FS_B_ADMISSION_DAY_MAIN",
            "publication_timing_window": "DAY_ONE_LABORATORY",
        }
    )
    assert risk_fio2 == "TREATMENT_ASSOCIATED_OXYGEN_FIO2"
    assert action_fio2 == "HOLD"

    p3_dir, wp01_dir = _setup_p3_and_pkg(tmp_path)
    res = finalize_scientific_approval_and_freeze(
        data_dir=SYNTH_DATA,
        phase03_dir=p3_dir,
        output_dir=wp01_dir,
        governance=_synthetic_governance(),
        project_root=PROJECT_ROOT,
        synthetic_test_approval=True,
    )
    stats = res["cohort_statistics"]
    assert stats["cohort_A_early_event_sensitivity"]["n_records"] < stats["cohort_A"]["n_records"]
    es_df = pd.read_csv(
        wp01_dir / "frozen" / "cohorts" / "cohort_A_early_event_sensitivity_frozen.csv", dtype=str
    )
    for col in ("dischargeDay", "time.of.death..days.from.admission.", "re.admission.time..days.from.admission."):
        assert col not in es_df.columns
