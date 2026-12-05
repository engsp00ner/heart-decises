"""Comprehensive 24-test scientific, adversarial, and governance verification suite for WP04-A."""

from __future__ import annotations

import json
import shutil
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dataset_inspection.config import compute_file_sha256
from wp04a.clinical_utility import compute_brier_skill_score_with_ci
from wp04a.decision_gate import evaluate_scientific_decision_gate
from wp04a.freeze_package import validate_freeze_approval_payload, validate_timing_approval_payload
from wp04a.io_utils import ApprovalError, AuditError, CheckpointError, GovernanceError
from wp04a.pipeline import run_wp04a
from wp04a.provenance import load_and_verify_wp01_wp02_wp03, load_sensitivity_development_splits
from wp04a.robustness import restrict_fold_registry_to_cohort, run_fold_local_refit_with_nested_sigmoid
from wp04a.stability_diagnostics import diagnose_zero_importance_rankings
from wp04a.timing_audit import TIMING_CATEGORIES, classify_predictor_timing
from wp04a.verifier import scan_aggregate_privacy, verify_wp04a

ROOT = Path(__file__).resolve().parents[1]
SYN_WP01 = ROOT / "results" / "work_package_01" / "synthetic"
SYN_WP02 = ROOT / "results" / "work_package_02" / "synthetic_final"
SYN_WP03 = ROOT / "results" / "work_package_03" / "synthetic_final"
BASE_CFG = ROOT / "configs" / "work_package_04a.json"


def _fast_wp04a_config(tmp_dir: Path, *, n_rep: int = 100) -> Path:
    cfg = json.loads(BASE_CFG.read_text(encoding="utf-8"))
    cfg["bootstrap"]["n_replicates"] = n_rep
    cfg_path = tmp_dir / "wp04a_test_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg_path


@pytest.fixture(scope="module")
def completed_synthetic_wp04a(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    base = tmp_path_factory.mktemp("wp04a_e2e_shared")
    cfg_path = _fast_wp04a_config(base, n_rep=100)
    out_dir = base / "wp04a_out"
    run_wp04a(SYN_WP01, SYN_WP02, SYN_WP03, out_dir, cfg_path, "synthetic", resume=False)
    ver = verify_wp04a(out_dir)
    assert ver["passed"] is True, f"Shared WP04-A fixture failed: {ver['errors']}"
    return {"base": base, "cfg": cfg_path, "out": out_dir}


def test_01_wp01_wp02_wp03_provenance_enforcement(tmp_path: Path) -> None:
    cfg = json.loads(BASE_CFG.read_text(encoding="utf-8"))
    bad_wp03 = tmp_path / "bad_wp03"
    shutil.copytree(SYN_WP03, bad_wp03)
    ver_p = bad_wp03 / "verification" / "verification.json"
    ver_doc = json.loads(ver_p.read_text(encoding="utf-8"))
    ver_doc["passed"] = False
    ver_doc["errors"] = ["tampered"]
    ver_p.write_text(json.dumps(ver_doc), encoding="utf-8")
    with pytest.raises(AuditError, match="verification"):
        load_and_verify_wp01_wp02_wp03(SYN_WP01, SYN_WP02, bad_wp03, tmp_path / "out", "synthetic", cfg)


def test_02_frozen_candidate_preservation(
    completed_synthetic_wp04a: dict[str, Path], tmp_path: Path
) -> None:
    spec = json.loads(
        (completed_synthetic_wp04a["out"] / "freeze_package" / "proposed_model_freeze_spec.json").read_text(encoding="utf-8")
    )
    assert [c["candidate_id"] for c in spec["candidates"]] == ["C01", "C02", "C03", "C04"]
    assert [c["wp02_experiment_id"] for c in spec["candidates"]] == [
        "E01_FS_B_logistic_regression",
        "E06_xgboost_full",
        "E04_logistic_regression_l1_30",
        "E06_nested_logistic_regression",
    ]
    bad_wp03 = tmp_path / "bad_cand_wp03"
    shutil.copytree(SYN_WP03, bad_wp03)
    reg_p = bad_wp03 / "candidate_registry" / "candidate_registry.json"
    reg_doc = json.loads(reg_p.read_text(encoding="utf-8"))
    reg_doc["candidates"][2]["method"] = "mi"
    reg_p.write_text(json.dumps(reg_doc), encoding="utf-8")
    # Update manifest hash so candidate preservation check is directly hit
    man_p = bad_wp03 / "manifest.json"
    man_doc = json.loads(man_p.read_text(encoding="utf-8"))
    man_doc["artifacts"]["candidate_registry/candidate_registry.json"] = compute_file_sha256(reg_p)
    man_p.write_text(json.dumps(man_doc), encoding="utf-8")
    cfg = json.loads(BASE_CFG.read_text(encoding="utf-8"))
    with pytest.raises(AuditError, match="mismatch"):
        load_and_verify_wp01_wp02_wp03(SYN_WP01, SYN_WP02, bad_wp03, tmp_path / "out", "synthetic", cfg)


def test_03_protected_path_isolation(tmp_path: Path) -> None:
    cfg = json.loads(BASE_CFG.read_text(encoding="utf-8"))
    with pytest.raises(GovernanceError):
        load_and_verify_wp01_wp02_wp03(SYN_WP01, SYN_WP02, SYN_WP03, SYN_WP03 / "nested", "synthetic", cfg)
    with pytest.raises(GovernanceError, match="protected WP04-A directory"):
        load_and_verify_wp01_wp02_wp03(SYN_WP01, SYN_WP02, SYN_WP03, tmp_path / "out_local", "restricted_local", cfg)


def test_04_holdout_access_prohibition(
    completed_synthetic_wp04a: dict[str, Path], tmp_path: Path
) -> None:
    out = completed_synthetic_wp04a["out"]
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    f_man = json.loads((out / "freeze_package" / "final_model_freeze_manifest.json").read_text(encoding="utf-8"))
    assert man["holdout_accessed"] is False
    assert man["holdout_scored"] is False
    assert f_man["holdout_accessed"] is False
    assert f_man["holdout_scored"] is False

    bad_wp01 = tmp_path / "bad_wp01_holdout"
    shutil.copytree(SYN_WP01, bad_wp01)
    (bad_wp01 / "phase_04" / "splits" / "holdout_sealed" / "holdout_access_audit.log").write_text(
        "accessed\n", encoding="utf-8"
    )
    cfg = json.loads(BASE_CFG.read_text(encoding="utf-8"))
    with pytest.raises(GovernanceError, match="holdout"):
        load_and_verify_wp01_wp02_wp03(bad_wp01, SYN_WP02, SYN_WP03, tmp_path / "out", "synthetic", cfg)


def test_05_timing_evidence_classification() -> None:
    c1 = classify_predictor_timing("CCI.score")
    c2 = classify_predictor_timing("D.dimer")
    c3 = classify_predictor_timing("pH")
    c4 = classify_predictor_timing("dischargeDay")
    c5 = classify_predictor_timing("re.admission.within.28.days")
    c6 = classify_predictor_timing("undocumented.mystery.field", register_row={"documented_measurement_time": "UNDOCUMENTED", "evidence_confidence": "LOW"})
    assert c1["temporal_eligibility"] == "VERIFIED_AVAILABLE_AT_PREDICTION"
    assert c2["temporal_eligibility"] == "AVAILABLE_WITHIN_DEFINED_BASELINE_WINDOW"
    assert c3["temporal_eligibility"] == "TIMING_UNCERTAIN"
    assert c4["temporal_eligibility"] == "POST_PREDICTION"
    assert c5["temporal_eligibility"] == "OUTCOME_RELATED_OR_LEAKAGE"
    assert c6["temporal_eligibility"] == "INSUFFICIENT_DOCUMENTATION"
    for c in (c1, c2, c3, c4, c5, c6):
        assert c["temporal_eligibility"] in TIMING_CATEGORIES


def test_06_prevention_of_automatic_scientific_approval(completed_synthetic_wp04a: dict[str, Path]) -> None:
    out = completed_synthetic_wp04a["out"]
    f_man = json.loads((out / "freeze_package" / "final_model_freeze_manifest.json").read_text(encoding="utf-8"))
    assert f_man["signed"] is False
    assert f_man["wp04b_holdout_unsealing_authorized"] is False

    e14_rep = json.loads((out / "timing_audit" / "e14_timing_audit_report.json").read_text(encoding="utf-8"))
    with pytest.raises(ApprovalError, match="placeholder"):
        validate_timing_approval_payload(
            {"reviewer_identity": "AI", "approval_date": date.today().isoformat(), "predictor_decisions": {}},
            e14_rep,
            data_mode="restricted_local",
        )
    with pytest.raises(GovernanceError, match="synthetic_test_approval"):
        validate_freeze_approval_payload(
            {
                "reviewer_identity": "Dr. Researcher",
                "approval_date": date.today().isoformat(),
                "synthetic_test_approval": True,
                "approval_status": "APPROVED",
                "approved_primary_candidate": "C03",
                "approved_calibration_method": "sigmoid",
            },
            data_mode="restricted_local",
        )


def test_07_detection_of_unavailable_at_prediction_predictors() -> None:
    bad_oxy = classify_predictor_timing("oxygen.inhalation")
    bad_lvef = classify_predictor_timing("LVEF")
    bad_visit = classify_predictor_timing("visit.times")
    assert bad_oxy["temporal_eligibility"] == "POST_PREDICTION"
    assert bad_lvef["temporal_eligibility"] == "TIMING_UNCERTAIN"
    assert bad_visit["temporal_eligibility"] == "OUTCOME_RELATED_OR_LEAKAGE"


def test_08_outcome_and_cohort_consistency(
    completed_synthetic_wp04a: dict[str, Path], tmp_path: Path
) -> None:
    t17 = pd.read_csv(completed_synthetic_wp04a["out"] / "tables" / "T17_outcome_and_cohort_validity_summary.csv")
    assert set(t17["cohort_key"]) == {"cohort_A", "cohort_B", "cohort_C", "cohort_A_early_event_sensitivity"}
    assert (t17["endpoint_column"] == "re.admission.within.28.days").all()
    assert (t17["endpoint_horizon_days"] == 28).all()

    cfg = json.loads(BASE_CFG.read_text(encoding="utf-8"))
    wp01_b, _, _ = load_and_verify_wp01_wp02_wp03(SYN_WP01, SYN_WP02, SYN_WP03, tmp_path / "o8", "synthetic", cfg)
    bad_p4 = tmp_path / "bad_p4_outcome"
    shutil.copytree(wp01_b["p4_dir"], bad_p4)
    cb_path = bad_p4 / "splits" / "development" / "cohort_B_development.csv"
    cb_df = pd.read_csv(cb_path, dtype=str, keep_default_na=False)
    cb_df.loc[0, "re.admission.within.28.days"] = "0" if cb_df.loc[0, "re.admission.within.28.days"] == "1" else "1"
    cb_df.to_csv(cb_path, index=False)
    wp01_b["p4_dir"] = bad_p4
    wp01_b["split_manifest"]["artifact_hashes"]["splits/development/cohort_B_development.csv"] = compute_file_sha256(cb_path)
    with pytest.raises(AuditError, match="Outcome discrepancy"):
        load_sensitivity_development_splits(wp01_b, cfg)


def test_09_sensitivity_cohort_development_isolation(tmp_path: Path) -> None:
    cfg = json.loads(BASE_CFG.read_text(encoding="utf-8"))
    wp01_b, _, _ = load_and_verify_wp01_wp02_wp03(SYN_WP01, SYN_WP02, SYN_WP03, tmp_path / "o9", "synthetic", cfg)
    bad_p4 = tmp_path / "bad_p4_iso"
    shutil.copytree(wp01_b["p4_dir"], bad_p4)
    cb_path = bad_p4 / "splits" / "development" / "cohort_B_development.csv"
    cb_df = pd.read_csv(cb_path, dtype=str, keep_default_na=False)
    cb_df.loc[0, "inpatient.number"] = "HOLDOUT-LEAK-99999"
    cb_df.to_csv(cb_path, index=False)
    wp01_b["p4_dir"] = bad_p4
    wp01_b["split_manifest"]["artifact_hashes"]["splits/development/cohort_B_development.csv"] = compute_file_sha256(cb_path)
    with pytest.raises(GovernanceError, match="outside primary development split"):
        load_sensitivity_development_splits(wp01_b, cfg)


def test_10_patient_level_grouping_consistency(tmp_path: Path) -> None:
    cfg = json.loads(BASE_CFG.read_text(encoding="utf-8"))
    wp01_b, _, _ = load_and_verify_wp01_wp02_wp03(SYN_WP01, SYN_WP02, SYN_WP03, tmp_path / "o10", "synthetic", cfg)
    cohort_b_pids = wp01_b["sensitivity_splits"]["cohort_B"]["patient_set"]
    restricted = restrict_fold_registry_to_cohort(wp01_b["fold_registry"], cohort_b_pids)
    for outer in restricted["primary_outer_cv"]:
        tr, va = set(outer["train_patient_ids"]), set(outer["val_patient_ids"])
        assert not (tr & va)
        assert (tr | va) == cohort_b_pids


def test_11_fold_local_preprocessing_and_selection(tmp_path: Path) -> None:
    cfg = json.loads(BASE_CFG.read_text(encoding="utf-8"))
    wp01_b, wp02_b, wp03_b = load_and_verify_wp01_wp02_wp03(SYN_WP01, SYN_WP02, SYN_WP03, tmp_path / "o11", "synthetic", cfg)
    c03_spec = next(c for c in cfg["preserved_candidates"] if c["candidate_id"] == "C03")
    res_df = run_fold_local_refit_with_nested_sigmoid(
        c03_spec,
        wp01_b["dev_df"],
        wp01_b["y"],
        wp01_b["pid_col"],
        wp01_b["records"],
        wp01_b["gate"]["approved_fs_b"],
        wp01_b["fold_registry"],
        wp02_b["provenance"]["config"],
        wp03_b["provenance"]["config"]["calibration"],
        missing_strategy="harmonized_median",
        add_missing_indicators=False,
    )
    assert len(res_df) == len(wp01_b["dev_df"])
    assert np.isfinite(res_df["p_uncalibrated"]).all()
    assert np.isfinite(res_df["p_nested_sigmoid"]).all()


def test_12_matched_prediction_comparisons(completed_synthetic_wp04a: dict[str, Path]) -> None:
    t21 = pd.read_csv(completed_synthetic_wp04a["out"] / "tables" / "T21_full_vs_reduced_feature_efficiency.csv")
    ap_row = t21[(t21["state_key"] == "uncalibrated") & (t21["metric_or_attribute"] == "average_precision")].iloc[0]
    assert np.isclose(
        float(ap_row["c03_l1_top30"]) - float(ap_row["c01_full_fs_b"]),
        float(ap_row["diff_c03_minus_c01"]),
        atol=1e-10,
    )


def test_13_missingness_analysis_correctness(completed_synthetic_wp04a: dict[str, Path]) -> None:
    out = completed_synthetic_wp04a["out"]
    t19 = pd.read_csv(out / "tables" / "T19_missingness_robustness_analysis.csv")
    miss_doc = json.loads((out / "robustness" / "e16_missingness_summary.json").read_text(encoding="utf-8"))
    assert (t19["analysis_type"] == "fold_local_imputation_sensitivity").any()
    assert "C01" in miss_doc["lr_missing_indicator_coef_shares"]
    assert miss_doc["patient_missingness_burden"]["n_predictors_all_missing_in_dev"] >= 1


def test_14_small_subgroup_handling(completed_synthetic_wp04a: dict[str, Path]) -> None:
    t20 = pd.read_csv(completed_synthetic_wp04a["out"] / "tables" / "T20_subgroup_performance_and_uncertainty.csv")
    supp = t20[t20["result_availability"] == "SUPPRESSED_SMALL_CELL_PRIVACY"]
    assert len(supp) > 0
    assert supp["average_precision"].isna().all()
    assert supp["auroc"].isna().all()
    for col in ("n", "events"):
        vals = pd.to_numeric(t20[col], errors="coerce").dropna()
        assert not ((vals > 0) & (vals < 5)).any()


def test_15_feature_selection_frequency_calculation(completed_synthetic_wp04a: dict[str, Path]) -> None:
    t22 = pd.read_csv(completed_synthetic_wp04a["out"] / "tables" / "T22_feature_selection_stability_and_ranking_diagnostics.csv")
    t13 = pd.read_csv(SYN_WP03 / "tables" / "T13_reduced_feature_selection_stability.csv")
    m = pd.merge(t22[["feature", "selection_frequency_top_k"]], t13[["feature", "selection_frequency_top_k"]], on="feature")
    assert np.allclose(m["selection_frequency_top_k_x"], m["selection_frequency_top_k_y"])


def test_16_zero_importance_ranking_diagnostics(completed_synthetic_wp04a: dict[str, Path]) -> None:
    e18 = json.loads((completed_synthetic_wp04a["out"] / "stability_diagnostics" / "e18_stability_diagnostics_report.json").read_text(encoding="utf-8"))
    assert e18["exact_match_to_neg_score_then_alphabetical_all_folds"] is True
    assert e18["mechanism_diagnosis"] == "TIED_ZERO_COEFFICIENTS_WITH_ALPHABETICAL_TIE_BREAKER_AND_FIXED_TOP_K_PADDING"
    # Verify corrupted ordering is flagged
    bad_df = pd.DataFrame(
        {
            "fold": [0, 0],
            "feature": ["Z_feat", "A_feat"],
            "rank": [1, 2],
            "importance": [0.0, 0.0],
            "selected_top_k": [1, 1],
        }
    )
    bad_diag = diagnose_zero_importance_rankings(bad_df, ["A_feat", "Z_feat"], top_k=2)
    assert bad_diag["exact_match_to_neg_score_then_alphabetical_all_folds"] is False
    assert bad_diag["mechanism_diagnosis"] == "RANKING_IMPLEMENTATION_DISCREPANCY_DETECTED"


def test_17_brier_skill_score_computation() -> None:
    y = np.array([0, 0, 0, 1, 1, 0, 0, 1, 0, 0])
    p_mod = np.array([0.1, 0.1, 0.2, 0.8, 0.7, 0.2, 0.1, 0.6, 0.2, 0.1])
    p_ref = np.full_like(p_mod, 0.3)
    idx = np.tile(np.arange(len(y)), (20, 1))
    res = compute_brier_skill_score_with_ci(y, p_mod, p_ref, idx)
    expected = 1.0 - np.mean((p_mod - y) ** 2) / np.mean((p_ref - y) ** 2)
    assert np.isclose(res["brier_skill_score"], expected, atol=1e-10)
    assert res["brier_skill_score"] > 0.0


def test_18_decision_curve_baseline_comparisons(completed_synthetic_wp04a: dict[str, Path]) -> None:
    t23 = pd.read_csv(completed_synthetic_wp04a["out"] / "tables" / "T23_clinical_utility_and_baseline_comparison.csv")
    assert (t23["thresholds_clinically_validated"] == False).all()
    assert "n_thresholds_exceeding_all_and_prev_baseline" in t23.columns


def test_19_scientific_decision_gate_behavior(completed_synthetic_wp04a: dict[str, Path], tmp_path: Path) -> None:
    out = completed_synthetic_wp04a["out"]
    cfg = json.loads(BASE_CFG.read_text(encoding="utf-8"))
    wp01_b, _, wp03_b = load_and_verify_wp01_wp02_wp03(SYN_WP01, SYN_WP02, SYN_WP03, tmp_path / "o19", "synthetic", cfg)
    e14_res = {"report": json.loads((out / "timing_audit" / "e14_timing_audit_report.json").read_text(encoding="utf-8"))}
    e15_res = {"report": json.loads((out / "cohort_audit" / "e15_cohort_validity_report.json").read_text(encoding="utf-8"))}
    e16_res = {
        "t18_df": pd.read_csv(out / "tables" / "T18_cohort_sensitivity_analysis.csv"),
        "t20_df": pd.read_csv(out / "tables" / "T20_subgroup_performance_and_uncertainty.csv"),
    }
    e17_res = {"report": json.loads((out / "feature_efficiency" / "e17_feature_efficiency_report.json").read_text(encoding="utf-8"))}
    e18_res = {"report": json.loads((out / "stability_diagnostics" / "e18_stability_diagnostics_report.json").read_text(encoding="utf-8"))}
    e19_res = {"report": json.loads((out / "clinical_utility" / "e19_clinical_utility_report.json").read_text(encoding="utf-8"))}

    # Unsigned -> REVISE
    rev_gate = evaluate_scientific_decision_gate(
        wp01_b, wp03_b, e14_res, e15_res, e16_res, e17_res, e18_res, e19_res,
        timing_approval_verified=False, freeze_approval_verified=False, data_mode="synthetic"
    )
    assert rev_gate["overall_decision"] == "REVISE"

    # Both human approvals verified -> GO
    go_gate = evaluate_scientific_decision_gate(
        wp01_b, wp03_b, e14_res, e15_res, e16_res, e17_res, e18_res, e19_res,
        timing_approval_verified=True, freeze_approval_verified=True, data_mode="synthetic"
    )
    assert go_gate["overall_decision"] == "GO"

    # Critical leakage -> NO-GO even with approvals
    bad_e14 = {"report": {**e14_res["report"], "critical_leakage_predictors": ["dischargeDay"]}}
    nogo_gate = evaluate_scientific_decision_gate(
        wp01_b, wp03_b, bad_e14, e15_res, e16_res, e17_res, e18_res, e19_res,
        timing_approval_verified=True, freeze_approval_verified=True, data_mode="synthetic"
    )
    assert nogo_gate["overall_decision"] == "NO-GO"


def test_20_model_freeze_approval_enforcement(tmp_path: Path) -> None:
    cfg_p = _fast_wp04a_config(tmp_path, n_rep=60)
    out = tmp_path / "wp04a_app"
    run_wp04a(SYN_WP01, SYN_WP02, SYN_WP03, out, cfg_p, "synthetic", resume=False)
    e14_rep = json.loads((out / "timing_audit" / "e14_timing_audit_report.json").read_text(encoding="utf-8"))
    t_app = tmp_path / "t_app.json"
    f_app = tmp_path / "f_app.json"
    t_app.write_text(
        json.dumps(
            {
                "reviewer_identity": "Dr. Jane Clinical",
                "approval_date": date.today().isoformat(),
                "synthetic_test_approval": True,
                "predictor_decisions": {
                    f: "RETAIN_WITH_RETROSPECTIVE_CAVEAT" for f in e14_rep["uncertain_or_insufficient_predictors"]
                },
            }
        ),
        encoding="utf-8",
    )
    f_app.write_text(
        json.dumps(
            {
                "reviewer_identity": "Dr. Jane Clinical",
                "approval_date": date.today().isoformat(),
                "synthetic_test_approval": True,
                "approval_status": "APPROVED",
                "approved_primary_candidate": "C03",
                "approved_calibration_method": "sigmoid",
            }
        ),
        encoding="utf-8",
    )
    res = run_wp04a(
        SYN_WP01, SYN_WP02, SYN_WP03, out, cfg_p, "synthetic", resume=True,
        signed_timing_approval_path=t_app, signed_freeze_approval_path=f_app
    )
    assert res["decision_gate"] == "GO"
    assert res["freeze_status"] == "SIGNED_FROZEN_READY_FOR_WP04B"
    ver = verify_wp04a(out)
    assert ver["passed"] is True, ver["errors"]


def test_21_resume_and_checkpoint_recovery(tmp_path: Path) -> None:
    cfg_p = _fast_wp04a_config(tmp_path, n_rep=60)
    out = tmp_path / "wp04a_resume"
    run_wp04a(SYN_WP01, SYN_WP02, SYN_WP03, out, cfg_p, "synthetic", resume=False)

    # Delete final stage checkpoint & manifest to simulate interruption before completion
    (out / "checkpoints" / "stage_figures.json").unlink()
    (out / "manifest.json").unlink()
    run_wp04a(SYN_WP01, SYN_WP02, SYN_WP03, out, cfg_p, "synthetic", resume=True)
    assert verify_wp04a(out)["passed"] is True

    # Corrupted stage output must fail closed on resume
    t16_p = out / "tables" / "T16_clinical_predictor_timing_audit.csv"
    t16_p.write_text(t16_p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(CheckpointError, match="Corrupted"):
        run_wp04a(SYN_WP01, SYN_WP02, SYN_WP03, out, cfg_p, "synthetic", resume=True)


def test_22_aggregate_privacy_protection(
    completed_synthetic_wp04a: dict[str, Path], tmp_path: Path
) -> None:
    out = completed_synthetic_wp04a["out"]
    dev_df = pd.read_csv(SYN_WP01 / "phase_04" / "splits" / "development" / "cohort_A_development.csv", dtype=str)
    pids = dev_df["inpatient.number"].str.strip().tolist()
    assert scan_aggregate_privacy(out, pids) == []

    # Inject a patient ID into copy and verify detection
    bad_out = tmp_path / "bad_privacy"
    shutil.copytree(out, bad_out)
    rep = bad_out / "execution_report.txt"
    rep.write_text(rep.read_text(encoding="utf-8") + f"\nLEAKED={pids[0]}\n", encoding="utf-8")
    leaks = scan_aggregate_privacy(bad_out, pids)
    assert any("privacy_leak_patient_id" in e for e in leaks)


def test_23_original_input_immutability(completed_synthetic_wp04a: dict[str, Path]) -> None:
    prov = json.loads((completed_synthetic_wp04a["out"] / "provenance.json").read_text(encoding="utf-8"))
    for grp in ("wp01_inputs", "wp02_inputs", "wp03_inputs"):
        for path_str, expected_sha in prov[grp].items():
            assert compute_file_sha256(Path(path_str)) == expected_sha


def test_24_verification_failure_on_modified_artifacts(
    completed_synthetic_wp04a: dict[str, Path], tmp_path: Path
) -> None:
    bad_out = tmp_path / "bad_mod"
    shutil.copytree(completed_synthetic_wp04a["out"], bad_out)
    t21_p = bad_out / "tables" / "T21_full_vs_reduced_feature_efficiency.csv"
    t21_p.write_text(t21_p.read_text(encoding="utf-8").replace("average_precision", "avg_prec"), encoding="utf-8")
    ver = verify_wp04a(bad_out)
    assert ver["passed"] is False
    assert "artifact_hash_mismatch" in ver["errors"]
