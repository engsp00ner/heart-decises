"""Standalone independent WP03 integrity, metric recomputation, and privacy verifier."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from dataset_inspection.config import compute_file_sha256
from preprocessing.splitting import load_development_dataset
from wp03.bootstrap import safe_log_loss
from wp03.calibration import compute_calibration_intercept_and_slope
from wp03.decision_curve import compute_net_benefit_curve
from wp03.io_utils import load_oof_csv, read_json, safe_child, write_json

EXPECTED_CANDIDATES = {
    "C01": "E01_FS_B_logistic_regression",
    "C02": "E06_xgboost_full",
    "C03": "E04_logistic_regression_l1_30",
    "C04": "E06_nested_logistic_regression",
}

REQUIRED_TABLES = (
    "T08_shortlisted_candidate_registry.csv",
    "T09_development_discrimination_ci.csv",
    "T10_calibration_metrics_before_after.csv",
    "T11_paired_model_comparisons.csv",
    "T12_decision_curve_net_benefit_summary.csv",
    "T13_reduced_feature_selection_stability.csv",
    "T14_final_development_candidate_assessment.csv",
    "T15_wp04_scientific_handoff.csv",
)

REQUIRED_METADATA_COLS = {
    "data_source_status",
    "evaluation_cohort",
    "evidence_level",
    "calibration_status",
}

REQUIRED_FIGURES = (
    "fig_01_candidate_roc_curves",
    "fig_02_candidate_pr_curves",
    "fig_03_ap_auroc_confidence_intervals",
    "fig_04_paired_ap_differences",
    "fig_05_uncalibrated_reliability_diagrams",
    "fig_06_calibrated_reliability_diagrams",
    "fig_07_brier_logloss_comparison",
    "fig_08_calibration_intercept_slope",
    "fig_09_decision_curve_analysis",
    "fig_10_net_benefit_differences",
    "fig_11_l1_top30_feature_stability",
    "fig_12_model_selection_evidence_summary",
)


def _locate_wp01_and_wp02(provenance: dict[str, Any]) -> tuple[Path, Path]:
    wp01_fold = next(
        Path(p) for p in provenance["wp01_inputs"] if Path(p).name == "fold_registry.json"
    )
    wp02_ver = next(
        Path(p) for p in provenance["wp02_inputs"] if Path(p).name == "verification.json"
    )
    return wp01_fold.parents[1], wp02_ver.parent


def _scan_aggregate_privacy(output_dir: Path, patient_ids: list[str]) -> list[str]:
    """Ensure aggregate tables/reports contain zero patient_id columns or raw patient IDs."""
    errors: list[str] = []
    # Check CSVs in aggregate directories for forbidden patient_id column
    agg_dirs = (
        "tables",
        "candidate_registry",
        "integrity_audit",
        "paired_comparisons",
        "decision_curves",
        "feature_stability",
        "wp04_handoff",
    )
    agg_files: list[Path] = []
    for d in agg_dirs:
        p = output_dir / d
        if p.is_dir():
            agg_files.extend(f for f in p.rglob("*") if f.is_file())
    for extra in (
        output_dir / "execution_report.txt",
        output_dir / "discrimination" / "e08_discrimination_summary.json",
        output_dir / "discrimination" / "e08_threshold_metrics.csv",
        output_dir / "discrimination" / "e08_roc_pr_curves.csv",
        output_dir / "calibration" / "e09_calibration_summary.json",
        output_dir / "calibration" / "e09_calibration_curves.csv",
    ):
        if extra.is_file():
            agg_files.append(extra)

    # Filter sufficiently specific IDs (>= 5 chars) to avoid colliding with counts like "1" or "12".
    specific_ids = [pid for pid in set(patient_ids) if len(pid) >= 5]
    pattern = (
        re.compile(r"(?<![A-Za-z0-9_-])(?:" + "|".join(re.escape(pid) for pid in specific_ids) + r")(?![A-Za-z0-9_-])")
        if specific_ids
        else None
    )

    for f in agg_files:
        if f.suffix.lower() == ".csv":
            cols = set(pd.read_csv(f, nrows=0).columns)
            if "patient_id" in cols or "inpatient.number" in cols:
                errors.append(f"privacy_leak_column:{f.name}")
        if f.suffix.lower() in {".csv", ".json", ".txt", ".md"} and pattern is not None:
            text = f.read_text(encoding="utf-8", errors="ignore")
            if pattern.search(text):
                errors.append(f"privacy_leak_patient_id:{f.name}")
    return errors


def verify_wp03(output_dir: Path) -> dict[str, Any]:
    """Independently verify WP03 manifest, governance, metrics, tables, figures, and privacy."""
    output_dir = Path(output_dir).resolve()
    errors: list[str] = []
    verified_count = 0

    try:
        manifest = read_json(output_dir / "manifest.json")
        recorded_artifacts: dict[str, str] = manifest.get("artifacts", {})
        for rel, expected_sha in recorded_artifacts.items():
            target = safe_child(output_dir, rel)
            if not target.is_file() or compute_file_sha256(target) != expected_sha:
                errors.append("artifact_hash_mismatch")
            else:
                verified_count += 1

        actual_files = {
            p.relative_to(output_dir).as_posix()
            for p in output_dir.rglob("*")
            if p.is_file()
            and p.relative_to(output_dir).as_posix() not in {"manifest.json", "verification/verification.json"}
            and not p.name.endswith(".tmp")
        }
        if actual_files != set(recorded_artifacts.keys()):
            errors.append("manifest_inventory_mismatch")

        if (
            manifest.get("holdout_accessed") is not False
            or manifest.get("holdout_scored") is not False
            or manifest.get("inputs_unmodified") is not True
        ):
            errors.append("governance_failure")

        provenance = read_json(output_dir / "provenance.json")
        for group in ("wp01_inputs", "wp02_inputs"):
            for path_str, expected_sha in provenance.get(group, {}).items():
                p = Path(path_str)
                if not p.is_file() or compute_file_sha256(p) != expected_sha:
                    errors.append("input_hash_mismatch")

        wp01_dir, wp02_dir = _locate_wp01_and_wp02(provenance)
        frozen = read_json(wp01_dir / "frozen" / "frozen_dataset_manifest.json")
        for rel, expected_sha in frozen.get("frozen_artifact_hashes", {}).items():
            target = safe_child(wp01_dir / "frozen", rel)
            if not target.is_file() or compute_file_sha256(target) != expected_sha:
                errors.append("frozen_input_hash_mismatch")

        split_manifest = read_json(wp01_dir / "phase_04" / "split_manifest.json")
        if split_manifest.get("holdout_sealed") is not True or (
            wp01_dir / "phase_04" / "splits" / "holdout_sealed" / "holdout_access_audit.log"
        ).exists():
            errors.append("holdout_isolation_violation")

        wp02_ver = read_json(wp02_dir / "verification.json")
        if wp02_ver.get("passed") is not True or wp02_ver.get("errors"):
            errors.append("wp02_verification_invalid")

        # Verify preserved candidate registry and E07 audit
        reg = read_json(output_dir / "candidate_registry" / "candidate_registry.json")
        cands = reg.get("candidates", [])
        if [c.get("candidate_id") for c in cands] != list(EXPECTED_CANDIDATES.keys()):
            errors.append("candidate_registry_ids_mismatch")
        for c in cands:
            if c.get("wp02_experiment_id") != EXPECTED_CANDIDATES.get(c.get("candidate_id")):
                errors.append("candidate_experiment_mismatch")

        audit_doc = read_json(output_dir / "integrity_audit" / "e07_audit_report.json")
        if audit_doc.get("overall_passed") is not True or audit_doc.get("hard_failures"):
            errors.append("e07_audit_not_passed")

        # Load WP01 dev dataset & fold registry independently for metric recomputation
        dev_df = load_development_dataset(wp01_dir / "phase_04")
        pid_col = str(split_manifest["grouping_identifier"])
        tgt_col = str(split_manifest["target_column"])
        dev_pids = dev_df[pid_col].astype(str).str.strip().tolist()
        dev_y = pd.to_numeric(dev_df[tgt_col], errors="raise").to_numpy(dtype=int)
        fold_registry = read_json(wp01_dir / "phase_04" / "fold_registry.json")
        outer_folds_by_id = {int(f["fold_id"]): set(str(x).strip() for x in f["val_patient_ids"]) for f in fold_registry["primary_outer_cv"]}

        # Check all 8 required tables & metadata
        for tbl_name in REQUIRED_TABLES:
            tbl_path = output_dir / "tables" / tbl_name
            if not tbl_path.is_file():
                errors.append(f"missing_table:{tbl_name}")
            else:
                df_tbl = pd.read_csv(tbl_path)
                if len(df_tbl) == 0:
                    errors.append(f"empty_table:{tbl_name}")
                if not REQUIRED_METADATA_COLS.issubset(set(df_tbl.columns)):
                    errors.append(f"missing_table_metadata:{tbl_name}")

        t09 = pd.read_csv(output_dir / "tables" / "T09_development_discrimination_ci.csv")
        t10 = pd.read_csv(output_dir / "tables" / "T10_calibration_metrics_before_after.csv")
        t11 = pd.read_csv(output_dir / "tables" / "T11_paired_model_comparisons.csv")
        t12 = pd.read_csv(output_dir / "tables" / "T12_decision_curve_net_benefit_summary.csv")
        t14 = pd.read_csv(output_dir / "tables" / "T14_final_development_candidate_assessment.csv")

        if set(t09["candidate_id"]) != set(EXPECTED_CANDIDATES) or set(t14["candidate_id"]) != set(EXPECTED_CANDIDATES):
            errors.append("missing_candidate_in_summary_tables")

        pred_dir = output_dir / "calibration" / "predictions"
        probs_by_state: dict[str, dict[str, np.ndarray]] = {}
        for cid in EXPECTED_CANDIDATES:
            probs_by_state[cid] = {}
            for state in (
                "uncalibrated",
                "nested_sigmoid",
                "nested_isotonic",
                "conditional_sigmoid",
                "conditional_isotonic",
            ):
                oof = load_oof_csv(pred_dir / f"{cid}_{state}_oof.csv")
                if oof["patient_id"].duplicated().any() or oof["patient_id"].tolist() != dev_pids:
                    errors.append("oof_alignment_mismatch")
                if not np.array_equal(oof["y"].to_numpy(dtype=int), dev_y):
                    errors.append("oof_outcome_mismatch")
                p_vec = oof["p"].to_numpy(dtype=float)
                if not np.isfinite(p_vec).all() or ((p_vec < 0.0) | (p_vec > 1.0)).any():
                    errors.append("invalid_probabilities")
                for fid, expected_pids in outer_folds_by_id.items():
                    if set(oof.loc[oof["fold"] == fid, "patient_id"]) != expected_pids:
                        errors.append("fold_membership_mismatch")
                probs_by_state[cid][state] = p_vec

                # Recompute calibration & proper scoring metrics and verify vs T10
                row_t10 = t10[(t10["candidate_id"] == cid) & (t10["state_key"] == state)]
                if len(row_t10) != 1:
                    errors.append("t10_coverage_mismatch")
                else:
                    r10 = row_t10.iloc[0]
                    ll_val, _ = safe_log_loss(dev_y, p_vec, eps=1e-15)
                    b_val = float(brier_score_loss(dev_y, p_vec))
                    slope_info = compute_calibration_intercept_and_slope(dev_y, p_vec, eps=1e-15)
                    if not np.isclose(float(r10["brier"]), b_val, atol=1e-8) or not np.isclose(
                        float(r10["log_loss"]), ll_val, atol=1e-8
                    ):
                        errors.append("t10_metric_mismatch")
                    if pd.notna(r10["calibration_slope"]) and np.isfinite(slope_info["calibration_slope"]):
                        if not np.isclose(float(r10["calibration_slope"]), slope_info["calibration_slope"], atol=1e-5):
                            errors.append("t10_slope_mismatch")

            # Verify T09 discrimination metrics
            p_raw = probs_by_state[cid]["uncalibrated"]
            r09 = t09[t09["candidate_id"] == cid].iloc[0]
            ll_raw, _ = safe_log_loss(dev_y, p_raw, eps=1e-15)
            checks_t09 = {
                "average_precision": float(average_precision_score(dev_y, p_raw)),
                "auroc": float(roc_auc_score(dev_y, p_raw)),
                "brier": float(brier_score_loss(dev_y, p_raw)),
                "log_loss": ll_raw,
            }
            if int(r09["n"]) != len(dev_y) or int(r09["events"]) != int(dev_y.sum()):
                errors.append("t09_count_mismatch")
            for m, val in checks_t09.items():
                if not np.isclose(float(r09[m]), val, atol=1e-8):
                    errors.append("t09_metric_mismatch")

        # Recompute T11 paired point differences
        for r11 in t11.itertuples():
            pa = probs_by_state[r11.candidate_a][r11.state_key]
            pb = probs_by_state[r11.candidate_b][r11.state_key]
            if r11.metric == "average_precision":
                diff = float(average_precision_score(dev_y, pa) - average_precision_score(dev_y, pb))
            elif r11.metric == "auroc":
                diff = float(roc_auc_score(dev_y, pa) - roc_auc_score(dev_y, pb))
            elif r11.metric == "brier":
                diff = float(brier_score_loss(dev_y, pa) - brier_score_loss(dev_y, pb))
            else:
                la, _ = safe_log_loss(dev_y, pa, eps=1e-15)
                lb, _ = safe_log_loss(dev_y, pb, eps=1e-15)
                diff = float(la - lb)
            if not np.isclose(float(r11.point_diff), diff, atol=1e-8):
                errors.append("t11_paired_diff_mismatch")

        # Recompute T12 DCA anchor net benefits
        anchors = sorted(t12["threshold"].unique().tolist())
        for cid in EXPECTED_CANDIDATES:
            for skey in ("uncalibrated", "nested_sigmoid", "nested_isotonic"):
                sub = t12[(t12["candidate_id"] == cid) & (t12["state_key"] == skey)].sort_values("threshold")
                expected_dca = compute_net_benefit_curve(dev_y, probs_by_state[cid][skey], np.array(anchors))
                if not np.allclose(sub["net_benefit_model"].to_numpy(), expected_dca["net_benefit_model"].to_numpy(), atol=1e-8):
                    errors.append("t12_dca_mismatch")

        # Verify all 12 figures in 300-DPI PNG + SVG
        for fig_name in REQUIRED_FIGURES:
            png_path = output_dir / "figures" / f"{fig_name}.png"
            svg_path = output_dir / "figures" / f"{fig_name}.svg"
            if not png_path.is_file() or not svg_path.is_file():
                errors.append(f"missing_figure:{fig_name}")
            else:
                with Image.open(png_path) as im:
                    dpi = im.info.get("dpi", (0, 0))
                    if not np.allclose(dpi, [300, 300], atol=0.5):
                        errors.append(f"figure_dpi_not_300:{fig_name}")

        # Verify WP04 handoff
        handoff = read_json(output_dir / "wp04_handoff" / "wp04_handoff.json")
        if (
            handoff.get("holdout_accessed") is not False
            or handoff.get("holdout_scored") is not False
            or handoff.get("final_evaluation_authorized") is not False
            or len(handoff.get("candidates", [])) != 4
        ):
            errors.append("wp04_handoff_invalid")

        # Verify zero protected patient data leakage in aggregate outputs
        errors.extend(_scan_aggregate_privacy(output_dir, dev_pids))

    except Exception as exc:
        errors.append(f"verifier_exception:{type(exc).__name__}")

    result = {
        "passed": len(errors) == 0,
        "errors": sorted(set(errors)),
        "verified_artifact_count": verified_count,
        "scope": (
            "Artifact SHA-256 inventory, WP01/WP02 provenance, preserved C01-C04 registry, E07 audit, "
            "independent metric/calibration/DCA/paired-diff recomputation, T08-T15 + 12 300-DPI PNG/SVG figures, "
            "WP04 handoff isolation, and aggregate privacy scan; not scientific approval or holdout validation."
        ),
    }
    write_json(output_dir / "verification" / "verification.json", result)
    return result
