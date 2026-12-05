"""Experiment E07: Fail-closed prediction artifact, alignment, and holdout isolation audit."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from experiments.core import metrics as wp02_metrics
from wp03.io_utils import AuditError, safe_child, write_json

REQUIRED_REGISTRY_FIELDS = (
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
)


def _digest_list(values: list[Any]) -> str:
    joined = "|".join(str(v) for v in values).encode("utf-8")
    return hashlib.sha256(joined).hexdigest()


def run_e07_audit(
    wp01_bundle: dict[str, Any],
    wp02_bundle: dict[str, Any],
    candidate_registry: dict[str, Any],
    candidate_artifacts: dict[str, dict[str, Any]],
    output_dir: Path,
) -> dict[str, Any]:
    """Run all 10 mandatory E07 artifact, alignment, provenance, and isolation checks."""
    dev_df = wp01_bundle["dev_df"]
    pid_col = wp01_bundle["pid_col"]
    dev_pids = dev_df[pid_col].astype(str).str.strip().tolist()
    dev_y = wp01_bundle["y"]
    n_dev = len(dev_df)
    n_events = int(np.sum(dev_y))
    fold_registry = wp01_bundle["fold_registry"]
    allowed_fs_b = set(wp01_bundle["gate"]["approved_fs_b"])
    outer_folds_by_id = {f["fold_id"]: f for f in fold_registry["primary_outer_cv"]}

    wp02_agg_by_exp = {
        row["experiment"]: row for _, row in wp02_bundle["aggregate_metrics"].iterrows()
    }

    checks: dict[str, dict[str, Any]] = {}
    hard_failures: list[str] = []

    # 1. WP02 verification provenance
    wp02_ver = wp02_bundle["verification"]
    c1_pass = bool(wp02_ver.get("passed") is True and not wp02_ver.get("errors"))
    checks["wp02_verification_provenance"] = {
        "passed": c1_pass,
        "wp02_run_hash": wp02_bundle["manifest"].get("run_hash"),
        "wp02_data_mode": wp02_bundle["manifest"].get("data_mode"),
    }
    if not c1_pass:
        hard_failures.append("wp02_verification_provenance")

    # 2. Candidate registry integrity
    entries = candidate_registry.get("candidates", [])
    expected_ids = ["C01", "C02", "C03", "C04"]
    expected_exps = {
        "C01": "E01_FS_B_logistic_regression",
        "C02": "E06_xgboost_full",
        "C03": "E04_logistic_regression_l1_30",
        "C04": "E06_nested_logistic_regression",
    }
    missing_fields = [
        (e.get("candidate_id"), f)
        for e in entries
        for f in REQUIRED_REGISTRY_FIELDS
        if f not in e
    ]
    c2_pass = (
        [e.get("candidate_id") for e in entries] == expected_ids
        and all(e.get("wp02_experiment_id") == expected_exps[e["candidate_id"]] for e in entries)
        and not missing_fields
    )
    checks["candidate_registry_integrity"] = {
        "passed": c2_pass,
        "candidate_count": len(entries),
        "missing_fields_count": len(missing_fields),
    }
    if not c2_pass:
        hard_failures.append("candidate_registry_integrity")

    # 3-8. Per-candidate OOF alignment, identity, outcome, duplicates, probability validity, fold isolation
    dev_pid_digest = _digest_list(dev_pids)
    dev_y_digest = _digest_list(dev_y.tolist())
    expected_row_idx = list(range(n_dev))

    coverage_ok = True
    identity_ok = True
    outcome_ok = True
    dup_miss_ok = True
    prob_ok = True
    isolation_ok = True
    per_candidate_summary: dict[str, Any] = {}
    bias_audit: dict[str, Any] = {}
    reference_fold_digest: str | None = None

    for cid in expected_ids:
        art = candidate_artifacts[cid]
        spec = art["spec"]
        oof = art["oof_df"]
        details = art["details"]

        cand_cov = (
            list(oof.columns) == ["row_index", "patient_id", "y", "p", "fold"]
            and len(oof) == n_dev
            and oof["row_index"].tolist() == expected_row_idx
        )
        coverage_ok = coverage_ok and cand_cov

        oof_pids = oof["patient_id"].astype(str).str.strip().tolist()
        cand_id_ok = _digest_list(oof_pids) == dev_pid_digest and oof_pids == dev_pids
        identity_ok = identity_ok and cand_id_ok

        oof_y = oof["y"].to_numpy(dtype=int)
        cand_y_ok = np.array_equal(oof_y, dev_y) and set(np.unique(oof_y).tolist()).issubset({0, 1})
        outcome_ok = outcome_ok and cand_y_ok

        dup_count = int(oof["patient_id"].duplicated().sum())
        miss_count = int((oof["patient_id"] == "").sum())
        cand_dup_ok = (dup_count == 0) and (miss_count == 0) and (set(oof_pids) == set(dev_pids))
        dup_miss_ok = dup_miss_ok and cand_dup_ok

        probs = oof["p"].to_numpy(dtype=float)
        nonfinite_count = int((~np.isfinite(probs)).sum())
        out_of_range_count = int(((probs < 0.0) | (probs > 1.0)).sum()) if nonfinite_count == 0 else n_dev
        cand_prob_ok = (nonfinite_count == 0) and (out_of_range_count == 0)
        prob_ok = prob_ok and cand_prob_ok

        # Fold membership & provenance isolation
        cand_iso_ok = True
        fold_digest = _digest_list(oof["fold"].tolist())
        if reference_fold_digest is None:
            reference_fold_digest = fold_digest
        elif fold_digest != reference_fold_digest:
            cand_iso_ok = False

        if len(details) != len(outer_folds_by_id):
            cand_iso_ok = False
        for d in details:
            fid = int(d["fold"])
            if fid not in outer_folds_by_id:
                cand_iso_ok = False
                continue
            orig = outer_folds_by_id[fid]
            tr_set = set(str(x) for x in orig["train_patient_ids"])
            va_set = set(str(x) for x in orig["val_patient_ids"])
            oof_fold_pids = set(oof.loc[oof["fold"] == fid, "patient_id"].tolist())
            if oof_fold_pids != va_set or (tr_set & va_set):
                cand_iso_ok = False
            selected = list(d.get("selected", []))
            if not set(selected).issubset(allowed_fs_b) or len(set(selected)) != len(selected):
                cand_iso_ok = False
            if spec["method"] == "l1" and len(selected) > spec["k"]:
                cand_iso_ok = False
            if spec["optimize"] and not d.get("tuning"):
                cand_iso_ok = False

        # Verify recomputed OOF metrics match WP02 aggregate_metrics.csv (when reused)
        if cand_prob_ok and cand_y_ok:
            recomp = wp02_metrics(oof_y, probs, wp02_bundle["provenance"]["config"]["threshold"])
            exp_id = spec["wp02_experiment_id"]
            if not art["reconstructed"] and exp_id in wp02_agg_by_exp:
                agg_row = wp02_agg_by_exp[exp_id]
                for mname in ("average_precision", "auroc", "brier", "log_loss"):
                    if not np.isclose(float(agg_row[mname]), float(recomp[mname]), atol=1e-10):
                        cand_iso_ok = False
        isolation_ok = isolation_ok and cand_iso_ok

        per_candidate_summary[cid] = {
            "wp02_experiment_id": spec["wp02_experiment_id"],
            "artifact_source": spec["artifact_locations"]["artifact_source"],
            "n_rows": int(len(oof)),
            "events": int(np.sum(oof_y)) if cand_y_ok else None,
            "duplicate_patient_count": dup_count,
            "missing_patient_count": miss_count,
            "nonfinite_prob_count": nonfinite_count,
            "out_of_range_prob_count": out_of_range_count,
            "exact_zero_prob_count": int((probs == 0.0).sum()) if cand_prob_ok else None,
            "exact_one_prob_count": int((probs == 1.0).sum()) if cand_prob_ok else None,
            "extreme_low_lt_1e15_count": int((probs < 1e-15).sum()) if cand_prob_ok else None,
            "extreme_high_gt_1m1e15_count": int((probs > 1.0 - 1e-15).sum()) if cand_prob_ok else None,
            "coverage_ok": cand_cov,
            "identity_ok": cand_id_ok,
            "outcome_ok": cand_y_ok,
            "isolation_ok": cand_iso_ok,
        }

        bias_audit[cid] = {
            "selection_bias_tier": spec["selection_bias_tier"],
            "outer_oof_used_to_shortlist_candidate": True,
            "internal_tuning_or_selection_nested_inside_outer_folds": spec["method"] == "adaptive" or spec["optimize"],
            "note": spec["statistical_limitations"],
        }

    checks["aligned_oof_coverage"] = {"passed": coverage_ok, "expected_n": n_dev}
    checks["patient_identity_alignment"] = {
        "passed": identity_ok,
        "patient_order_sha256": dev_pid_digest,
        "aligned_n": n_dev,
    }
    checks["outcome_and_cohort_consistency"] = {
        "passed": outcome_ok and (n_dev == int(fold_registry["development_patient_count"])) and (n_events == int(fold_registry["development_positive_count"])),
        "n_dev": n_dev,
        "events_dev": n_events,
        "outcome_vector_sha256": dev_y_digest,
    }
    checks["duplicate_and_missing_patients"] = {"passed": dup_miss_ok}
    checks["probability_validity"] = {"passed": prob_ok}
    checks["oof_training_isolation_provenance"] = {
        "passed": isolation_ok,
        "shared_fold_assignment_sha256": reference_fold_digest,
    }

    for k, v in checks.items():
        if not v["passed"] and k not in hard_failures:
            hard_failures.append(k)

    # 9. Post-selection bias audit (methodological warning check - always logged)
    checks["post_selection_bias_audit"] = {
        "passed": True,
        "exploratory_post_selection_bias_present": True,
        "per_candidate": bias_audit,
        "conclusion": (
            "All four candidates were shortlisted after inspecting outer WP02 results, and C01-C04 vary in "
            "nested tuning/selection scope. WP03 statistical comparisons and model selection are explicitly "
            "labeled exploratory."
        ),
    }

    # 10. Final holdout isolation
    p4_dir = wp01_bundle["p4_dir"]
    split_manifest = wp01_bundle["split_manifest"]
    holdout_policy_path = safe_child(p4_dir, "splits/holdout_sealed/holdout_access_policy.json")
    holdout_audit_log = safe_child(p4_dir, "splits/holdout_sealed/holdout_access_audit.log")
    c10_pass = (
        split_manifest.get("holdout_sealed") is True
        and split_manifest.get("holdout_feature_statistics_exposed") is False
        and holdout_policy_path.is_file()
        and not holdout_audit_log.exists()
        and wp02_bundle["manifest"].get("holdout_accessed") is False
    )
    checks["final_holdout_isolation"] = {
        "passed": c10_pass,
        "holdout_sealed": bool(split_manifest.get("holdout_sealed")),
        "holdout_accessed": False,
        "holdout_audit_log_absent": not holdout_audit_log.exists(),
    }
    if not c10_pass:
        hard_failures.append("final_holdout_isolation")

    overall_passed = len(hard_failures) == 0
    report = {
        "experiment": "E07_prediction_artifact_audit",
        "data_mode": wp02_bundle["manifest"]["data_mode"],
        "overall_passed": overall_passed,
        "hard_failures": sorted(set(hard_failures)),
        "cohort_summary": {
            "n_development": n_dev,
            "events_development": n_events,
            "baseline_prevalence": float(n_events / n_dev) if n_dev > 0 else 0.0,
            "n_outer_folds": len(outer_folds_by_id),
        },
        "checks": checks,
        "per_candidate": per_candidate_summary,
        "privacy_guarantee": "Aggregate counts, SHA-256 digests, and booleans only; zero patient identifiers exposed.",
    }
    write_json(output_dir / "integrity_audit" / "e07_audit_report.json", report)
    if not overall_passed:
        raise AuditError(f"E07 prediction artifact audit failed: {sorted(set(hard_failures))}")
    return report
