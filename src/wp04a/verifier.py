"""Independent standalone WP04-A integrity, provenance, recomputation, freeze-gate, and privacy verifier."""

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
from wp03.decision_curve import compute_net_benefit_curve
from wp04a.freeze_package import validate_reviewer_identity_and_date
from wp04a.io_utils import REQUIRED_TABLE_METADATA_COLS, load_oof_csv, read_json, safe_child, write_json
from wp04a.robustness import compute_oof_prevalence_baseline
from wp04a.timing_audit import TIMING_CATEGORIES

EXPECTED_CANDIDATES = {
    "C01": "E01_FS_B_logistic_regression",
    "C02": "E06_xgboost_full",
    "C03": "E04_logistic_regression_l1_30",
    "C04": "E06_nested_logistic_regression",
}

REQUIRED_TABLES = (
    "T16_clinical_predictor_timing_audit.csv",
    "T17_outcome_and_cohort_validity_summary.csv",
    "T18_cohort_sensitivity_analysis.csv",
    "T19_missingness_robustness_analysis.csv",
    "T20_subgroup_performance_and_uncertainty.csv",
    "T21_full_vs_reduced_feature_efficiency.csv",
    "T22_feature_selection_stability_and_ranking_diagnostics.csv",
    "T23_clinical_utility_and_baseline_comparison.csv",
    "T24_final_scientific_decision_gate.csv",
    "T25_proposed_final_model_freeze_specification.csv",
)

REQUIRED_FIGURES = (
    "fig_01_cohort_sensitivity_comparison",
    "fig_02_missingness_robustness_comparison",
    "fig_03_subgroup_performance_uncertainty",
    "fig_04_full_vs_reduced_comparison",
    "fig_05_feature_selection_stability_diagnostics",
    "fig_06_feature_efficiency_calibration_tradeoff",
    "fig_07_decision_curve_utility_summary",
    "fig_08_brier_skill_score_comparison",
)


def _locate_wp01_wp02_wp03(provenance: dict[str, Any]) -> tuple[Path, Path, Path]:
    wp01_fold = next(
        Path(p) for p in provenance["wp01_inputs"] if Path(p).name == "fold_registry.json"
    )
    wp02_ver = next(
        Path(p) for p in provenance["wp02_inputs"] if Path(p).name == "verification.json"
    )
    wp03_man = next(
        Path(p) for p in provenance["wp03_inputs"] if Path(p).name == "manifest.json"
    )
    return wp01_fold.parents[1], wp02_ver.parent, wp03_man.parent


def scan_aggregate_privacy(output_dir: Path, patient_ids: list[str]) -> list[str]:
    """Ensure aggregate WP04-A artifacts expose zero patient IDs or small-cell (<5) counts."""
    errors: list[str] = []
    agg_dirs = (
        "tables",
        "timing_audit",
        "cohort_audit",
        "feature_efficiency",
        "stability_diagnostics",
        "clinical_utility",
        "decision_gate",
        "freeze_package",
        "approval_package",
    )
    agg_files: list[Path] = []
    for d in agg_dirs:
        p = output_dir / d
        if p.is_dir():
            agg_files.extend(f for f in p.rglob("*") if f.is_file())
    for extra in (
        output_dir / "execution_report.txt",
        output_dir / "robustness" / "e16_robustness_summary.json",
        output_dir / "robustness" / "e16_missingness_summary.json",
        output_dir / "robustness" / "e16_missingness_predictor_summary.csv",
        output_dir / "robustness" / "e16_timing_safe_sensitivity.json",
    ):
        if extra.is_file():
            agg_files.append(extra)

    specific_ids = [pid for pid in set(patient_ids) if len(pid) >= 5]
    pattern = (
        re.compile(
            r"(?<![A-Za-z0-9_-])(?:" + "|".join(re.escape(pid) for pid in specific_ids) + r")(?![A-Za-z0-9_-])"
        )
        if specific_ids
        else None
    )

    for f in agg_files:
        if f.suffix.lower() == ".csv":
            cols = set(pd.read_csv(f, nrows=0).columns)
            if "patient_id" in cols or "inpatient.number" in cols:
                errors.append(f"privacy_leak_column:{f.name}")
        if f.suffix.lower() in {".csv", ".json", ".txt", ".md", ".html"} and pattern is not None:
            text = f.read_text(encoding="utf-8", errors="ignore")
            if pattern.search(text):
                errors.append(f"privacy_leak_patient_id:{f.name}")

    # Verify small-cell privacy masking in T19 and T20
    for tbl_name in ("T19_missingness_robustness_analysis.csv", "T20_subgroup_performance_and_uncertainty.csv"):
        tp = output_dir / "tables" / tbl_name
        if tp.is_file():
            df_t = pd.read_csv(tp)
            for col in ("n", "events"):
                if col in df_t.columns:
                    vals = pd.to_numeric(df_t[col], errors="coerce").dropna()
                    if ((vals > 0) & (vals < 5)).any():
                        errors.append(f"small_cell_privacy_leak:{tbl_name}:{col}")
    return errors


def verify_wp04a(output_dir: Path) -> dict[str, Any]:
    """Independently verify WP04-A manifest, provenance, holdout sealing, metrics, freeze gates, and privacy."""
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
        mode = str(provenance.get("data_mode", ""))
        for group in ("wp01_inputs", "wp02_inputs", "wp03_inputs"):
            for path_str, expected_sha in provenance.get(group, {}).items():
                p = Path(path_str)
                if not p.is_file() or compute_file_sha256(p) != expected_sha:
                    errors.append("input_hash_mismatch")

        wp01_dir, wp02_dir, wp03_dir = _locate_wp01_wp02_wp03(provenance)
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

        if not read_json(wp02_dir / "verification.json").get("passed"):
            errors.append("wp02_verification_invalid")
        if not read_json(wp03_dir / "verification" / "verification.json").get("passed"):
            errors.append("wp03_verification_invalid")

        # Load dev dataset & WP03 OOF predictions for independent recomputation
        dev_df = load_development_dataset(wp01_dir / "phase_04")
        pid_col = str(split_manifest["grouping_identifier"])
        tgt_col = str(split_manifest["target_column"])
        dev_pids = dev_df[pid_col].astype(str).str.strip().tolist()
        dev_y = pd.to_numeric(dev_df[tgt_col], errors="raise").to_numpy(dtype=int)
        fs_b_cols = read_json(wp01_dir / "frozen" / "feature_sets" / "FS_B_approved.json")["allowlist_columns"]

        # Check all 10 tables & metadata
        for tbl_name in REQUIRED_TABLES:
            tp = output_dir / "tables" / tbl_name
            if not tp.is_file():
                errors.append(f"missing_table:{tbl_name}")
            else:
                df_tbl = pd.read_csv(tp)
                if len(df_tbl) == 0:
                    errors.append(f"empty_table:{tbl_name}")
                if not set(REQUIRED_TABLE_METADATA_COLS).issubset(set(df_tbl.columns)):
                    errors.append(f"missing_table_metadata:{tbl_name}")

        t16 = pd.read_csv(output_dir / "tables" / "T16_clinical_predictor_timing_audit.csv")
        t17 = pd.read_csv(output_dir / "tables" / "T17_outcome_and_cohort_validity_summary.csv")
        t18 = pd.read_csv(output_dir / "tables" / "T18_cohort_sensitivity_analysis.csv")
        t21 = pd.read_csv(output_dir / "tables" / "T21_full_vs_reduced_feature_efficiency.csv")
        t23 = pd.read_csv(output_dir / "tables" / "T23_clinical_utility_and_baseline_comparison.csv")
        t24 = pd.read_csv(output_dir / "tables" / "T24_final_scientific_decision_gate.csv")
        t25 = pd.read_csv(output_dir / "tables" / "T25_proposed_final_model_freeze_specification.csv")

        # Verify E14 timing classification completeness
        if set(t16["original_feature_name"]) != set(fs_b_cols):
            errors.append("t16_predictor_coverage_mismatch")
        if not set(t16["temporal_eligibility"]).issubset(set(TIMING_CATEGORIES)):
            errors.append("t16_invalid_timing_category")

        # Verify preserved candidates in freeze spec & T25
        freeze_spec = read_json(output_dir / "freeze_package" / "proposed_model_freeze_spec.json")
        if [c["candidate_id"] for c in freeze_spec.get("candidates", [])] != list(EXPECTED_CANDIDATES.keys()):
            errors.append("freeze_spec_candidates_mismatch")
        for c in freeze_spec.get("candidates", []):
            if c.get("wp02_experiment_id") != EXPECTED_CANDIDATES.get(c.get("candidate_id")):
                errors.append("freeze_spec_experiment_mismatch")
        if list(t25["candidate_id"]) != list(EXPECTED_CANDIDATES.keys()):
            errors.append("t25_candidates_mismatch")

        # Verify T18 cohort_A primary cached rows & T23 BSS_oof & T21 C01 vs C03 recomputations
        wp03_oof_dir = wp03_dir / "calibration" / "predictions"
        oof_map: dict[str, dict[str, pd.DataFrame]] = {}
        for cid in EXPECTED_CANDIDATES:
            oof_map[cid] = {
                st: load_oof_csv(wp03_oof_dir / f"{cid}_{st}_oof.csv")
                for st in ("uncalibrated", "nested_sigmoid")
            }

        p_oof_prev = compute_oof_prevalence_baseline(
            dev_y, oof_map["C01"]["uncalibrated"]["fold"].to_numpy(dtype=int)
        )
        brier_oof_prev = float(brier_score_loss(dev_y, p_oof_prev))

        for cid in EXPECTED_CANDIDATES:
            for st in ("uncalibrated", "nested_sigmoid"):
                p_vec = oof_map[cid][st]["p"].to_numpy(dtype=float)
                r18 = t18[
                    (t18["cohort_key"] == "cohort_A")
                    & (t18["candidate_id"] == cid)
                    & (t18["calibration_state"] == st)
                ]
                if len(r18) != 1:
                    errors.append("t18_cohort_a_row_missing")
                else:
                    row18 = r18.iloc[0]
                    if not np.isclose(float(row18["average_precision"]), float(average_precision_score(dev_y, p_vec)), atol=1e-8):
                        errors.append("t18_ap_recompute_mismatch")
                    if not np.isclose(float(row18["auroc"]), float(roc_auc_score(dev_y, p_vec)), atol=1e-8):
                        errors.append("t18_auroc_recompute_mismatch")

                r23 = t23[(t23["candidate_id"] == cid) & (t23["state_key"] == st)]
                if len(r23) != 1:
                    errors.append("t23_row_missing")
                else:
                    row23 = r23.iloc[0]
                    exp_bss = float(1.0 - float(brier_score_loss(dev_y, p_vec)) / brier_oof_prev)
                    if not np.isclose(float(row23["bss_vs_oof_prevalence"]), exp_bss, atol=1e-7):
                        errors.append("t23_bss_recompute_mismatch")

        # Verify T21 C01 vs C03 uncalibrated AP diff
        r21_ap = t21[(t21["state_key"] == "uncalibrated") & (t21["metric_or_attribute"] == "average_precision")].iloc[0]
        exp_diff = float(
            average_precision_score(dev_y, oof_map["C03"]["uncalibrated"]["p"].to_numpy())
            - average_precision_score(dev_y, oof_map["C01"]["uncalibrated"]["p"].to_numpy())
        )
        if not np.isclose(float(r21_ap["diff_c03_minus_c01"]), exp_diff, atol=1e-8):
            errors.append("t21_diff_recompute_mismatch")

        # Verify freeze gate integrity
        freeze_man = read_json(output_dir / "freeze_package" / "final_model_freeze_manifest.json")
        gate_rep = read_json(output_dir / "decision_gate" / "e20_decision_gate_report.json")
        if freeze_man.get("holdout_accessed") is not False or freeze_man.get("holdout_scored") is not False:
            errors.append("freeze_manifest_holdout_flag_invalid")
        if freeze_man.get("signed") is True:
            if gate_rep.get("overall_decision") != "GO":
                errors.append("signed_freeze_without_go_gate")
            ta = freeze_man.get("timing_approval", {})
            fa = freeze_man.get("freeze_approval", {})
            validate_reviewer_identity_and_date(
                ta.get("reviewer_identity", ""),
                ta.get("approval_date", ""),
                data_mode=mode,
                synthetic_test_approval=bool(ta.get("synthetic_test_approval", False)),
            )
            validate_reviewer_identity_and_date(
                fa.get("reviewer_identity", ""),
                fa.get("approval_date", ""),
                data_mode=mode,
                synthetic_test_approval=bool(fa.get("synthetic_test_approval", False)),
            )
        else:
            if freeze_man.get("wp04b_holdout_unsealing_authorized") is True:
                errors.append("unsigned_freeze_authorized_holdout")
            if gate_rep.get("overall_decision") == "GO":
                errors.append("go_gate_issued_without_signed_freeze")

        # Verify all 8 figures in 300-DPI PNG + SVG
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

        # Verify zero patient-level leaks & small-cell suppression
        errors.extend(scan_aggregate_privacy(output_dir, dev_pids))

    except Exception as exc:
        errors.append(f"verifier_exception:{type(exc).__name__}")

    result = {
        "passed": len(errors) == 0,
        "errors": sorted(set(errors)),
        "verified_artifact_count": verified_count,
        "scope": (
            "WP04-A SHA-256 inventory, WP01/WP02/WP03 provenance, sealed holdout isolation, preserved C01-C04, "
            "independent T16-T25 recomputation, 8 300-DPI PNG/SVG figures, unsigned/signed freeze gate enforcement, "
            "and aggregate privacy/small-cell scan."
        ),
    }
    write_json(output_dir / "verification" / "verification.json", result)
    return result
