"""Comprehensive adversarial and scientific verification suite for Work Package 03 (tests 1-24)."""

from __future__ import annotations

import copy
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dataset_inspection.config import compute_file_sha256
from wp03.audit import run_e07_audit
from wp03.bootstrap import (
    compute_discrimination_metrics,
    evaluate_paired_bootstrap,
    generate_paired_bootstrap_indices,
    safe_log_loss,
)
from wp03.calibration import (
    IsotonicCalibrator,
    PlattCalibrator,
    assert_disjoint_calibration_sets,
    compute_calibration_intercept_and_slope,
    evaluate_calibrator_out_of_sample,
)
from wp03.decision_curve import compute_net_benefit_curve
from wp03.io_utils import AuditError, CalibrationLeakageError, CheckpointError, GovernanceError
from wp03.pipeline import run_wp03
from wp03.registry import load_wp01_and_wp02_inputs, resolve_or_reconstruct_candidates
from wp03.selection import _recommend_calibration_for_candidate
from wp03.stability import compute_pairwise_stability, run_e12_feature_stability
from wp03.verifier import _scan_aggregate_privacy, verify_wp03

ROOT = Path(__file__).resolve().parents[1]
SYN_WP01 = ROOT / "results" / "work_package_01" / "synthetic"
SYN_WP02 = ROOT / "results" / "work_package_02" / "synthetic_final"
BASE_CFG = ROOT / "configs" / "work_package_03.json"


def _fast_test_config(tmp_dir: Path, *, n_rep: int = 80, rep_l1: bool = False) -> Path:
    cfg = json.loads(BASE_CFG.read_text(encoding="utf-8"))
    cfg["bootstrap"]["n_replicates"] = n_rep
    cfg["feature_stability"]["run_repeated_l1_stability"] = rep_l1
    cfg_path = tmp_dir / "wp03_test_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg_path


@pytest.fixture(scope="module")
def completed_synthetic_wp03(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    base = tmp_path_factory.mktemp("wp03_e2e_shared")
    cfg_path = _fast_test_config(base, n_rep=100, rep_l1=True)
    out_dir = base / "wp03_out"
    run_wp03(SYN_WP01, SYN_WP02, out_dir, cfg_path, "synthetic", resume=False)
    ver = verify_wp03(out_dir)
    assert ver["passed"] is True, f"Shared fixture verification failed: {ver['errors']}"
    return {"base": base, "cfg": cfg_path, "out": out_dir}


def test_01_four_candidate_registry_integrity(completed_synthetic_wp03: dict[str, Path]) -> None:
    reg = json.loads(
        (completed_synthetic_wp03["out"] / "candidate_registry" / "candidate_registry.json").read_text(
            encoding="utf-8"
        )
    )
    cands = reg["candidates"]
    assert [c["candidate_id"] for c in cands] == ["C01", "C02", "C03", "C04"]
    assert [c["wp02_experiment_id"] for c in cands] == [
        "E01_FS_B_logistic_regression",
        "E06_xgboost_full",
        "E04_logistic_regression_l1_30",
        "E06_nested_logistic_regression",
    ]
    required_keys = {
        "candidate_id",
        "wp02_experiment_id",
        "model_family",
        "feature_set",
        "predictor_configuration",
        "feature_selection_procedure",
        "hyperparameter_configuration",
        "preprocessing_pipeline_identity",
        "frozen_wp01_hashes",
        "wp02_verification_provenance",
        "model_and_config_hashes",
        "original_exploratory_metrics",
        "shortlisting_rationale",
        "statistical_limitations",
        "calibration_compatibility",
        "artifact_locations",
    }
    for c in cands:
        assert required_keys.issubset(set(c.keys()))
    tiers = {c["candidate_id"]: c["selection_bias_tier"] for c in cands}
    assert len(set(tiers.values())) == 4


def test_02_candidate_config_and_hash_consistency(tmp_path: Path) -> None:
    cfg = json.loads(BASE_CFG.read_text(encoding="utf-8"))
    wp01_b, wp02_b = load_wp01_and_wp02_inputs(SYN_WP01, SYN_WP02, tmp_path / "out", "synthetic", cfg)
    reg, arts = resolve_or_reconstruct_candidates(wp01_b, wp02_b, tmp_path / "out", cfg, resume=False)
    for entry in reg["candidates"]:
        cid = entry["candidate_id"]
        hashes = entry["model_and_config_hashes"]
        assert compute_file_sha256(arts[cid]["oof_path"]) == hashes["oof_csv_sha256"]
        assert compute_file_sha256(arts[cid]["details_path"]) == hashes["details_json_sha256"]
        assert entry["preprocessing_pipeline_identity"]["preprocessing_specification_sha256"] == wp01_b["frozen_hashes"]["preprocessing_specification.json"]

    # Tampered WP02 checkpoint must fail closed rather than reconstructing over WP02.
    bad_wp02 = tmp_path / "bad_wp02"
    shutil.copytree(SYN_WP02, bad_wp02)
    oof_p = bad_wp02 / "checkpoints" / "E01_FS_B_logistic_regression" / "oof.csv"
    oof_p.write_text(oof_p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(AuditError, match="hash mismatch"):
        load_wp01_and_wp02_inputs(SYN_WP01, bad_wp02, tmp_path / "out2", "synthetic", cfg)


def test_03_oof_patient_alignment(tmp_path: Path) -> None:
    cfg = json.loads(BASE_CFG.read_text(encoding="utf-8"))
    wp01_b, wp02_b = load_wp01_and_wp02_inputs(SYN_WP01, SYN_WP02, tmp_path / "out", "synthetic", cfg)
    reg, arts = resolve_or_reconstruct_candidates(wp01_b, wp02_b, tmp_path / "out", cfg, resume=False)
    arts["C01"]["oof_df"] = arts["C01"]["oof_df"].iloc[::-1].reset_index(drop=True)
    with pytest.raises(AuditError, match="aligned_oof_coverage|patient_identity_alignment"):
        run_e07_audit(wp01_b, wp02_b, reg, arts, tmp_path / "out")


def test_04_duplicate_and_missing_patient_detection(tmp_path: Path) -> None:
    cfg = json.loads(BASE_CFG.read_text(encoding="utf-8"))
    wp01_b, wp02_b = load_wp01_and_wp02_inputs(SYN_WP01, SYN_WP02, tmp_path / "out", "synthetic", cfg)
    reg, arts = resolve_or_reconstruct_candidates(wp01_b, wp02_b, tmp_path / "out", cfg, resume=False)
    bad_oof = arts["C03"]["oof_df"].copy()
    bad_oof.loc[1, "patient_id"] = bad_oof.loc[0, "patient_id"]
    arts["C03"]["oof_df"] = bad_oof
    with pytest.raises(AuditError, match="duplicate_and_missing_patients|patient_identity_alignment"):
        run_e07_audit(wp01_b, wp02_b, reg, arts, tmp_path / "out")


def test_05_frozen_cohort_and_outcome_consistency(tmp_path: Path) -> None:
    cfg = json.loads(BASE_CFG.read_text(encoding="utf-8"))
    wp01_b, wp02_b = load_wp01_and_wp02_inputs(SYN_WP01, SYN_WP02, tmp_path / "out", "synthetic", cfg)
    reg, arts = resolve_or_reconstruct_candidates(wp01_b, wp02_b, tmp_path / "out", cfg, resume=False)
    arts["C04"]["oof_df"].loc[0, "y"] = 1 - int(arts["C04"]["oof_df"].loc[0, "y"])
    with pytest.raises(AuditError, match="outcome_and_cohort_consistency"):
        run_e07_audit(wp01_b, wp02_b, reg, arts, tmp_path / "out")


def test_06_prediction_probability_validity(tmp_path: Path) -> None:
    y = np.array([0, 1, 0, 1])
    p_extreme = np.array([0.0, 1.0, 0.25, 0.75], dtype=float)
    p_before = p_extreme.copy()
    ll, n_clip = safe_log_loss(y, p_extreme, eps=1e-15)
    assert np.isfinite(ll) and n_clip == 2
    np.testing.assert_array_equal(p_extreme, p_before)

    with pytest.raises(AuditError):
        compute_discrimination_metrics(y, np.array([0.1, np.nan, 0.2, 0.3]))
    with pytest.raises(AuditError):
        compute_discrimination_metrics(y, np.array([0.1, 1.05, 0.2, 0.3]))

    cfg = json.loads(BASE_CFG.read_text(encoding="utf-8"))
    wp01_b, wp02_b = load_wp01_and_wp02_inputs(SYN_WP01, SYN_WP02, tmp_path / "out", "synthetic", cfg)
    reg, arts = resolve_or_reconstruct_candidates(wp01_b, wp02_b, tmp_path / "out", cfg, resume=False)
    arts["C01"]["oof_df"].loc[0, "p"] = -0.01
    with pytest.raises(AuditError, match="probability_validity"):
        run_e07_audit(wp01_b, wp02_b, reg, arts, tmp_path / "out")


def test_07_holdout_access_prohibition(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import preprocessing.splitting as splitting

    monkeypatch.setattr(
        splitting,
        "load_sealed_holdout_dataset",
        lambda *a, **kw: pytest.fail("Sealed holdout loader must NEVER be called in WP03"),
    )
    cfg_path = _fast_test_config(tmp_path, n_rep=40, rep_l1=False)
    out = tmp_path / "wp03_no_holdout"
    res = run_wp03(SYN_WP01, SYN_WP02, out, cfg_path, "synthetic", resume=False)
    assert res["e07_passed"] is True
    handoff = json.loads((out / "wp04_handoff" / "wp04_handoff.json").read_text(encoding="utf-8"))
    assert handoff["holdout_accessed"] is False
    assert handoff["holdout_scored"] is False

    # CLI must refuse restricted_local without --authorized-offline
    spec = importlib.util.spec_from_file_location("wp03_cli", ROOT / "scripts" / "run_work_package_03.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(SystemExit, match="authorized-offline"):
        module.main(
            [
                "--wp01-dir",
                "F:/unread_wp01",
                "--wp02-dir",
                "F:/unread_wp02",
                "--output-dir",
                str(tmp_path / "unwritten"),
                "--data-mode",
                "restricted_local",
            ]
        )

    # Protected output path gate must fail before touching restricted inputs
    cfg = json.loads(BASE_CFG.read_text(encoding="utf-8"))
    with pytest.raises(GovernanceError, match="protected WP03"):
        load_wp01_and_wp02_inputs(Path("F:/never"), Path("F:/never2"), tmp_path / "bad", "restricted_local", cfg)


def test_08_bootstrap_pairing_correctness() -> None:
    rng = np.random.default_rng(7)
    y = (rng.random(120) < 0.2).astype(int)
    p1 = np.clip(0.15 + 0.4 * y + rng.normal(0, 0.1, 120), 0.01, 0.99)
    p2 = np.clip(0.20 + 0.3 * y + rng.normal(0, 0.1, 120), 0.01, 0.99)
    idx = generate_paired_bootstrap_indices(y, n_replicates=100, seed=123, stratified=True)
    res = evaluate_paired_bootstrap(y, {"A": p1, "B": p2, "A_copy": p1.copy()}, idx)
    np.testing.assert_allclose(res["arrays"]["A"]["average_precision"], res["arrays"]["A_copy"]["average_precision"])
    diff_identical = res["arrays"]["A"]["average_precision"] - res["arrays"]["A_copy"]["average_precision"]
    np.testing.assert_allclose(diff_identical, 0.0)
    # Verify exact row-by-row pairing against manual replicate 0 calculation.
    from sklearn.metrics import average_precision_score

    expected_ap_0 = average_precision_score(y[idx[0]], p1[idx[0]]) - average_precision_score(y[idx[0]], p2[idx[0]])
    actual_ap_0 = res["arrays"]["A"]["average_precision"][0] - res["arrays"]["B"]["average_precision"][0]
    assert np.isclose(actual_ap_0, expected_ap_0, atol=1e-12)


def test_09_ci_computation() -> None:
    rng = np.random.default_rng(99)
    y = np.array([0] * 160 + [1] * 40)
    p = np.clip(0.1 + 0.35 * y + rng.normal(0, 0.12, 200), 0.01, 0.99)
    idx = generate_paired_bootstrap_indices(y, n_replicates=200, seed=42, stratified=True)
    res = evaluate_paired_bootstrap(y, {"M": p}, idx, confidence_level=0.95)
    assert res["ci_type"] == "conditional_oof_bootstrap_ci"
    assert "Conditional uncertainty interval" in res["ci_scope_warning"]
    for m in ("average_precision", "auroc", "brier", "log_loss"):
        c = res["summaries"]["M"]["bootstrap_cis"][m]
        assert c["ci_lower"] <= c["ci_upper"]
        assert c["n_valid_replicates"] == 200 and c["n_invalid_replicates"] == 0


def test_10_sparse_event_edge_cases() -> None:
    y = np.array([0] * 38 + [1] * 2)
    p = np.linspace(0.02, 0.9, 40)
    # Unstratified resampling with only 2 positives out of 40 must produce some 0-positive draws cleanly.
    idx = generate_paired_bootstrap_indices(y, n_replicates=150, seed=1, stratified=False)
    res = evaluate_paired_bootstrap(y, {"S": p}, idx, sparse_event_warning_threshold=200)
    assert res["sparse_event_warning"] is not None
    assert res["n_invalid_discrimination_replicates"] > 0
    assert res["n_valid_discrimination_replicates"] + res["n_invalid_discrimination_replicates"] == 150
    ap_ci = res["summaries"]["S"]["bootstrap_cis"]["average_precision"]
    assert ap_ci["n_invalid_replicates"] == res["n_invalid_discrimination_replicates"]


def test_11_calibration_fold_independence(completed_synthetic_wp03: dict[str, Path]) -> None:
    out_dir = completed_synthetic_wp03["out"]
    fold_reg = json.loads((SYN_WP01 / "phase_04" / "fold_registry.json").read_text(encoding="utf-8"))
    outer_by_id = {int(f["fold_id"]): f for f in fold_reg["primary_outer_cv"]}
    for fid, fold in outer_by_id.items():
        val_set = set(fold["val_patient_ids"])
        ckpt = out_dir / "calibration" / "checkpoints" / f"C01_fold_{fid}"
        inner_oof = pd.read_csv(ckpt / "inner_oof.csv", dtype={"patient_id": str})
        outer_cal = pd.read_csv(ckpt / "outer_calibrated.csv", dtype={"patient_id": str})
        assert set(inner_oof["patient_id"]).isdisjoint(val_set)
        assert set(inner_oof["patient_id"]) == set(fold["train_patient_ids"])
        assert set(outer_cal["patient_id"]) == val_set


def test_12_prevent_calibrator_self_evaluation() -> None:
    p = np.array([0.1, 0.3, 0.6, 0.8])
    y = np.array([0, 0, 1, 1])
    with pytest.raises(CalibrationLeakageError, match="overlapping"):
        assert_disjoint_calibration_sets(["P1", "P2", "P3"], ["P3", "P4"])
    with pytest.raises(CalibrationLeakageError, match="overlapping"):
        evaluate_calibrator_out_of_sample(
            lambda: PlattCalibrator(),
            p,
            y,
            ["P1", "P2", "P3", "P4"],
            p[:2],
            ["P2", "P5"],
        )


def test_13_nested_model_selection_calibration_separation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import wp03.calibration as cal_mod

    cfg = json.loads(BASE_CFG.read_text(encoding="utf-8"))
    wp01_b, wp02_b = load_wp01_and_wp02_inputs(SYN_WP01, SYN_WP02, tmp_path / "out", "synthetic", cfg)
    _, arts = resolve_or_reconstruct_candidates(wp01_b, wp02_b, tmp_path / "out", cfg, resume=False)
    fold_reg = wp01_b["fold_registry"]
    outer_val_by_fid = {
        int(f["fold_id"]): {wp01_b["dev_df"].index[wp01_b["dev_df"][wp01_b["pid_col"]] == p][0] for p in f["val_patient_ids"]}
        for f in fold_reg["primary_outer_cv"]
    }

    seen_calls: list[tuple[int, set[int]]] = []
    orig_fit = cal_mod._fit_candidate_procedure_on_partition

    def spy_fit(*args, **kwargs):
        tr_idx = args[6]
        fold_seed_offset = kwargs.get("fold_seed_offset", args[-1])
        fid = (int(fold_seed_offset) - 1000) // 20
        assert set(map(int, tr_idx)).isdisjoint(outer_val_by_fid[fid])
        seen_calls.append((fid, set(map(int, tr_idx))))
        return orig_fit(*args, **kwargs)

    monkeypatch.setattr(cal_mod, "_fit_candidate_procedure_on_partition", spy_fit)
    c03_spec = arts["C03"]["spec"]
    res = cal_mod.run_nested_calibration_for_candidate(
        c03_spec,
        arts["C03"]["oof_df"],
        wp01_b,
        wp02_b["provenance"]["config"],
        cfg["calibration"],
        tmp_path / "out",
        "testhash_sep",
        False,
    )
    assert len(seen_calls) == sum(len(v) for v in fold_reg["nested_inner_cv"].values())
    assert np.isfinite(res["nested_sigmoid"]).all() and np.isfinite(res["nested_isotonic"]).all()


def test_14_isotonic_vs_sigmoid_calibration() -> None:
    rng = np.random.default_rng(14)
    z = rng.normal(0, 1.2, 400)
    p_raw = 1.0 / (1.0 + np.exp(-z))
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(-1.5 + 0.8 * z))))
    p_before = p_raw.copy()

    platt = PlattCalibrator().fit(p_raw[:250], y[:250])
    iso = IsotonicCalibrator().fit(p_raw[:250], y[:250])
    ps = platt.predict(p_raw[250:])
    pi = iso.predict(p_raw[250:])
    np.testing.assert_array_equal(p_raw, p_before)
    assert ((ps >= 0.0) & (ps <= 1.0)).all() and ((pi >= 0.0) & (pi <= 1.0)).all()

    # Parsimony rule must favor sigmoid unless isotonic clears BOTH Brier & LogLoss thresholds & boundary check.
    rules = json.loads(BASE_CFG.read_text(encoding="utf-8"))["calibration"]["parsimony_rules"]
    rows_small_gain = [
        {"state_key": "uncalibrated", "calibration_method": "uncalibrated", "brier": 0.120, "log_loss": 0.400, "calibration_slope": 0.8, "calibration_intercept": -0.5, "fraction_boundary_0_or_1": 0.0},
        {"state_key": "nested_sigmoid", "calibration_method": "sigmoid", "brier": 0.100, "log_loss": 0.340, "calibration_slope": 0.98, "calibration_intercept": 0.02, "fraction_boundary_0_or_1": 0.0},
        {"state_key": "nested_isotonic", "calibration_method": "isotonic", "brier": 0.0995, "log_loss": 0.338, "calibration_slope": 0.95, "calibration_intercept": 0.01, "fraction_boundary_0_or_1": 0.05},
    ]
    assert _recommend_calibration_for_candidate(rows_small_gain, rules)["recommended_method"] == "sigmoid"

    rows_large_gain = copy.deepcopy(rows_small_gain)
    rows_large_gain[2].update({"brier": 0.095, "log_loss": 0.320, "fraction_boundary_0_or_1": 0.04})
    assert _recommend_calibration_for_candidate(rows_large_gain, rules)["recommended_method"] == "isotonic"


def test_15_calibration_intercept_and_slope() -> None:
    rng = np.random.default_rng(15)
    z = rng.normal(0.0, 1.2, 4000)
    p_true = 1.0 / (1.0 + np.exp(-z))
    y_ideal = rng.binomial(1, p_true)
    ideal = compute_calibration_intercept_and_slope(y_ideal, p_true)
    assert abs(ideal["calibration_intercept"]) < 0.1
    assert abs(ideal["calibration_slope"] - 1.0) < 0.1

    p_miscal = 1.0 / (1.0 + np.exp(-(0.6 + 0.5 * z)))
    # Since logit(p_true) = (logit(p_miscal) - 0.6) / 0.5 = -1.2 + 2.0 * logit(p_miscal)
    y_shift = rng.binomial(1, p_true)
    shifted = compute_calibration_intercept_and_slope(y_shift, p_miscal)
    assert shifted["calibration_slope"] > 1.5
    assert shifted["calibration_intercept_joint"] < -0.8

    const_info = compute_calibration_intercept_and_slope(y_ideal, np.full(len(y_ideal), 0.5))
    assert np.isnan(const_info["calibration_slope"])


def test_16_decision_curve_analysis_formula() -> None:
    y = np.array([1, 0, 1, 0, 0, 1, 0, 0, 0, 0])
    p = np.array([0.8, 0.4, 0.35, 0.25, 0.15, 0.1, 0.08, 0.05, 0.03, 0.01])
    pt = 0.20
    df = compute_net_benefit_curve(y, p, np.array([pt]))
    # p >= 0.20 -> first 4 items: TP=2, FP=2, N=10 -> 2/10 - (2/10)*(0.2/0.8) = 0.2 - 0.05 = 0.15
    assert np.isclose(df.iloc[0]["net_benefit_model"], 0.15, atol=1e-12)


def test_17_treat_all_and_treat_none_baselines() -> None:
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])  # prev = 0.20
    p = np.linspace(0.05, 0.95, 10)
    thrs = np.array([0.10, 0.20, 0.30])
    df = compute_net_benefit_curve(y, p, thrs)
    assert np.allclose(df["net_benefit_treat_none"], 0.0)
    # At pt == prevalence (0.20), Treat-All net benefit = 0.2 - 0.8*(0.2/0.8) = 0.0
    assert np.isclose(df.iloc[1]["net_benefit_treat_all"], 0.0, atol=1e-12)
    assert df.iloc[0]["net_benefit_treat_all"] > 0.0
    assert df.iloc[2]["net_benefit_treat_all"] < 0.0
    assert np.allclose(df["delta_nb_vs_treat_all"], df["net_benefit_model"] - df["net_benefit_treat_all"])
    assert np.allclose(df["delta_nb_vs_treat_none"], df["net_benefit_model"])


def test_18_feature_selection_stability(completed_synthetic_wp03: dict[str, Path]) -> None:
    r1 = ["f1", "f2", "f3", "f4"]
    r2 = ["f2", "f3", "f4", "f1"]
    pw = compute_pairwise_stability([r1, r2], ["f1", "f2", "f3", "f4"], k=2)
    # Top-2 sets: {f1, f2} vs {f2, f3} -> overlap = 1/2 = 0.5, Jaccard = 1/3
    assert np.isclose(pw[0]["top_k_overlap"], 0.5)
    assert np.isclose(pw[0]["jaccard_similarity"], 1.0 / 3.0)

    t13 = pd.read_csv(
        completed_synthetic_wp03["out"] / "tables" / "T13_reduced_feature_selection_stability.csv"
    )
    assert {"feature", "selection_frequency_top_k", "repeated_l1_selection_freq", "redundancy_group", "correlated_group_member"}.issubset(set(t13.columns))
    assert (t13["selection_frequency_top_k"] >= 0.0).all() and (t13["selection_frequency_top_k"] <= 1.0).all()


def test_19_handling_missing_shap_artifacts(tmp_path: Path) -> None:
    wp02_no_shap = tmp_path / "wp02_no_shap"
    shutil.copytree(SYN_WP02, wp02_no_shap)
    for rel in (
        "T05_feature_stability.csv",
        "stability_pairwise_descriptive.csv",
        "shap_ranking_logistic_regression.csv",
    ):
        (wp02_no_shap / rel).unlink()
    shutil.rmtree(wp02_no_shap / "checkpoints" / "E04_logistic_regression_shap_30")
    # Recompute WP02 manifest without the removed SHAP files so provenance gate stays consistent.
    man = json.loads((wp02_no_shap / "manifest.json").read_text(encoding="utf-8"))
    for k in list(man["artifacts"]):
        if not (wp02_no_shap / k).exists():
            del man["artifacts"][k]
    (wp02_no_shap / "manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")

    cfg = json.loads(BASE_CFG.read_text(encoding="utf-8"))
    cfg["feature_stability"]["run_repeated_l1_stability"] = False
    wp01_b, wp02_b = load_wp01_and_wp02_inputs(SYN_WP01, wp02_no_shap, tmp_path / "out", "synthetic", cfg)
    _, arts = resolve_or_reconstruct_candidates(wp01_b, wp02_b, tmp_path / "out", cfg, resume=False)
    e12 = run_e12_feature_stability(wp01_b, wp02_b, arts, cfg, tmp_path / "out", "synthetic", "rh", False)
    assert e12["report"]["shap_artifacts_available"] is False
    assert e12["report"]["shap_status"] == "UNAVAILABLE_MISSING_SHAP_ARTIFACT"
    assert (e12["per_feature_df"]["shap_artifact_status"] == "UNAVAILABLE_MISSING_SHAP_ARTIFACT").all()


def test_20_reproducible_output_generation(tmp_path: Path) -> None:
    cfg_path = _fast_test_config(tmp_path, n_rep=60, rep_l1=False)
    out1 = tmp_path / "run_a"
    out2 = tmp_path / "run_b"
    run_wp03(SYN_WP01, SYN_WP02, out1, cfg_path, "synthetic", resume=False)
    run_wp03(SYN_WP01, SYN_WP02, out2, cfg_path, "synthetic", resume=False)

    for tbl in (
        "T09_development_discrimination_ci.csv",
        "T10_calibration_metrics_before_after.csv",
        "T11_paired_model_comparisons.csv",
        "T12_decision_curve_net_benefit_summary.csv",
        "T14_final_development_candidate_assessment.csv",
    ):
        pd.testing.assert_frame_equal(pd.read_csv(out1 / "tables" / tbl), pd.read_csv(out2 / "tables" / tbl))

    for fig_file in (out1 / "figures").iterdir():
        assert compute_file_sha256(fig_file) == compute_file_sha256(out2 / "figures" / fig_file.name)


def test_21_resume_and_checkpoint_recovery(tmp_path: Path) -> None:
    cfg_path = _fast_test_config(tmp_path, n_rep=50, rep_l1=False)
    out = tmp_path / "resume_run"
    run_wp03(SYN_WP01, SYN_WP02, out, cfg_path, "synthetic", resume=False)

    # Simulate partial interruption: remove stage checkpoints from E09 onward & fold 4 of C01.
    shutil.rmtree(out / "calibration" / "checkpoints" / "C01_fold_4")
    for stage in ("e09_calibration", "e10_comparisons", "e11_decision_curves", "e12_stability", "e13_selection_and_handoff", "figures"):
        (out / "checkpoints" / f"stage_{stage}.json").unlink()

    # Running without --resume must fail cleanly.
    with pytest.raises(CheckpointError):
        run_wp03(SYN_WP01, SYN_WP02, out, cfg_path, "synthetic", resume=False)

    # Running with --resume must recover missing fold & stages and pass standalone verifier.
    run_wp03(SYN_WP01, SYN_WP02, out, cfg_path, "synthetic", resume=True)
    ver = verify_wp03(out)
    assert ver["passed"] is True, ver["errors"]

    # Corrupting a stage checkpoint output must fail closed on resume.
    t09_path = out / "tables" / "T09_development_discrimination_ci.csv"
    t09_path.write_text(t09_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(CheckpointError, match="Corrupted"):
        run_wp03(SYN_WP01, SYN_WP02, out, cfg_path, "synthetic", resume=True)


def test_22_source_input_immutability(tmp_path: Path) -> None:
    wp01_copy = tmp_path / "wp01_copy"
    wp02_copy = tmp_path / "wp02_copy"
    shutil.copytree(SYN_WP01, wp01_copy)
    shutil.copytree(SYN_WP02, wp02_copy)
    # Re-point wp02 provenance inputs to wp01_copy is handled automatically by _resolve_wp01_input_match!
    before_hashes = {
        p.relative_to(tmp_path).as_posix(): compute_file_sha256(p)
        for root in (wp01_copy, wp02_copy)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }
    cfg_path = _fast_test_config(tmp_path, n_rep=40, rep_l1=False)
    run_wp03(wp01_copy, wp02_copy, tmp_path / "wp03_out", cfg_path, "synthetic", resume=False)
    after_hashes = {
        p.relative_to(tmp_path).as_posix(): compute_file_sha256(p)
        for root in (wp01_copy, wp02_copy)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }
    assert after_hashes == before_hashes


def test_23_no_protected_patient_data_disclosure(
    tmp_path: Path, completed_synthetic_wp03: dict[str, Path]
) -> None:
    out_dir = completed_synthetic_wp03["out"]
    dev_df = pd.read_csv(SYN_WP01 / "phase_04" / "splits" / "development" / "cohort_A_development.csv", dtype=str)
    pids = dev_df["inpatient.number"].tolist()
    assert _scan_aggregate_privacy(out_dir, pids) == []

    # Verify the privacy scanner catches an injected patient ID in an aggregate report.
    leak_dir = tmp_path / "leak_check"
    shutil.copytree(out_dir, leak_dir)
    rep = leak_dir / "execution_report.txt"
    rep.write_text(rep.read_text(encoding="utf-8") + f"\nLeaked ID: {pids[0]}\n", encoding="utf-8")
    leaks = _scan_aggregate_privacy(leak_dir, pids)
    assert any("privacy_leak_patient_id" in e for e in leaks)


def test_24_verification_failure_on_altered_artifacts(
    tmp_path: Path, completed_synthetic_wp03: dict[str, Path]
) -> None:
    altered_dir = tmp_path / "altered_wp03"
    shutil.copytree(completed_synthetic_wp03["out"], altered_dir)
    t09_path = altered_dir / "tables" / "T09_development_discrimination_ci.csv"
    df_t09 = pd.read_csv(t09_path)
    df_t09.loc[0, "average_precision"] = 0.999999
    df_t09.to_csv(t09_path, index=False)

    ver = verify_wp03(altered_dir)
    assert ver["passed"] is False
    assert "artifact_hash_mismatch" in ver["errors"]
    assert "t09_metric_mismatch" in ver["errors"]
